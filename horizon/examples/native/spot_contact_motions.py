"""Spot motions driven by joint torques through rigid-contact forward dynamics.

Variant of spot_motions: the controls are the twelve joint torques. Contact
forces are no longer decision variables; they are outputs of the constrained
forward dynamics. A per-node ``contact_active`` parameter encodes the contact
schedule (1 rigid, 0 detached), so one dynamics function covers every phase.
Baumgarte velocity stabilization with gain 1/dt keeps stance feet at rest
and replaces the stance velocity constraints of spot_motions. Rigid contact
removes no impact, so swing feet must touch down at rest: a touchdown
velocity constraint applies at the knot where each contact closes.

The schedule follows spot_motions on a 2.5 s horizon and scales with -N;
--dt defaults to 2.5 s / N. Explicit rigid-contact steps leave a stance
foot velocity residual that shrinks with dt; the default of 100 nodes
keeps foot drift at about 1 cm for the dynamic actions, against several
cm at 50. ``leap`` is the exception: its fast landings stop the swing feet
within one interval, and the following rigid step leaves about 2.7 m/s of
stance foot speed and 45 mm of drift. These fall roughly with dt**2:
-N 200 gives 0.9 m/s and 10 mm, -N 400 0.26 m/s and 2.6 mm.

Joint limits are smooth barrier residuals. Without them a solver can fold
a knee past its stop toward a leg singularity, where the constraint
Jacobian becomes ill-conditioned and the multipliers grow by orders of
magnitude.

``--backend native`` uses the Pinocchio-backed native graph on the
configuration manifold. ``--backend symbolic`` builds the same KKT system
from casadi_kin_dyn expressions on a Euclidean state.
"""

import casadi as cs
import numpy as np
from pathlib import Path

from horizon.examples.native.support import parse_options, configure_logging
from horizon.examples.native.spot_actions import ACTIONS
from horizon.problem import Problem
from horizon.solvers import Solver


CONTACTS = ("lf_foot", "rf_foot", "lh_foot", "rh_foot")
BACKENDS = ("native", "symbolic")


class NativeModel:
    """Native Pinocchio operations, configuration on its manifold."""

    def __init__(self, urdf):
        from horizon.robot import NativeRobot
        self.robot = NativeRobot(urdf)
        self.nq, self.nv, self.na = self.robot.nq, self.robot.nv, self.robot.na

    def neutral(self):
        return self.robot.configuration_space.neutral()

    def joint_iq(self, name):
        return self.robot.joint_iq(name)

    def integrate(self, q, displacement):
        return self.robot.integrate(q, displacement)

    def base_error(self, target, q):
        return self.robot.difference(target, q)[:6]

    def foot_position(self, frame, q):
        return self.robot.framePositions([frame], q)[:, 0]

    def foot_velocity(self, frame, q, v):
        return self.robot.frameVelocity(frame, q, v)[:3]

    def contact_dynamics(self, q, v, tau, activation, velocity_gain):
        return self.robot.contactDynamics(q, v, tau, CONTACTS, activation=activation,
                                          velocity_gain=velocity_gain)


class SymbolicModel:
    """casadi_kin_dyn expressions; the quaternion is four Euclidean coordinates."""

    def __init__(self, urdf):
        from casadi_kin_dyn import pycasadi_kin_dyn as kin_dyn
        model = kin_dyn.CasadiKinDyn(Path(urdf).read_text())
        world = kin_dyn.CasadiKinDyn.LOCAL_WORLD_ALIGNED
        self.nq, self.nv = model.nq(), model.nv()
        self.na = self.nv - 6
        self._joints = [name for name in model.joint_names() if name not in ("universe", "floating_base_joint")]
        self._integrate, self._rnea, self._crba = model.integrate(), model.rnea(), model.crba()
        self._fk = {frame: model.fk(frame) for frame in CONTACTS}
        self._jacobian = {frame: model.jacobian(frame, world) for frame in CONTACTS}
        self._velocity = {frame: model.frameVelocity(frame, world) for frame in CONTACTS}
        self._acceleration = {frame: model.frameAcceleration(frame, world) for frame in CONTACTS}

    def neutral(self):
        q = np.zeros(self.nq)
        q[6] = 1.0
        return q

    def joint_iq(self, name):
        return 7 + self._joints.index(name)

    def integrate(self, q, displacement):
        return self._integrate(q, displacement)

    def base_error(self, target, q):
        # Position and quaternion vector part, as in the Euclidean spot_motions.
        return q[:6] - target[:6]

    def foot_position(self, frame, q):
        return self._fk[frame](q)[0]

    def foot_velocity(self, frame, q, v):
        return self._velocity[frame](q, v)[0]

    def _drift(self, frame, q, v):
        """Classical foot acceleration at zero vdot. casadi_kin_dyn returns
        J vdot + Jdot v in the world-aligned frame, which lacks omega x v."""
        linear, angular = self._velocity[frame](q, v)
        return self._acceleration[frame](q, v, np.zeros(self.nv))[0] + cs.cross(angular, linear)

    def contact_dynamics(self, q, v, tau, activation, velocity_gain):
        """M a + h = S tau + J^T D f, D (J a + gamma + kv J v) = (D - I) f."""
        zero = np.zeros(self.nv)
        M, h = self._crba(q), self._rnea(q, v, zero)
        J = cs.vertcat(*[self._jacobian[frame](q)[:3, :] for frame in CONTACTS])
        gamma = cs.vertcat(*[self._drift(frame, q, v) for frame in CONTACTS])
        D = cs.diag(cs.vertcat(*[cs.repmat(activation[i], 3, 1) for i in range(len(CONTACTS))]))
        nc = 3*len(CONTACTS)
        kkt = cs.blockcat([[M, -J.T @ D], [D @ J, cs.DM.eye(nc) - D]])
        rhs = cs.vertcat(cs.vertcat(cs.DM.zeros(6, 1), tau) - h, -D @ (gamma + velocity_gain*J @ v))
        solution = cs.solve(kkt, rhs)
        return solution[:self.nv], solution[self.nv:]


def _numeric(value):
    return np.asarray(cs.DM(value) if isinstance(value, (cs.DM, cs.SX, cs.MX)) else value, dtype=float).ravel()


def _initial_configuration(model):
    q = model.neutral()
    for leg in ("lf", "rf", "lh", "rh"):
        q[model.joint_iq(f"{leg}_haa_joint")] = 0.0
        q[model.joint_iq(f"{leg}_hfe_joint")] = 0.9
        q[model.joint_iq(f"{leg}_kfe_joint")] = -1.52
    q[2] = 0.5
    q[2] -= min(_numeric(model.foot_position(frame, q))[2] for frame in CONTACTS)
    return q


def _joint_limits(urdf, model):
    """Position limits of the twelve leg joints, ordered as q[7:]."""
    import xml.etree.ElementTree as ET
    lower, upper = np.full(model.nq - 7, -np.inf), np.full(model.nq - 7, np.inf)
    for joint in ET.parse(urdf).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            index = model.joint_iq(joint.get("name")) - 7
            lower[index], upper[index] = float(limit.get("lower")), float(limit.get("upper"))
    return lower, upper


def _barrier(value):
    """Residual of value >= 0, elementwise."""
    return cs.fmin(value, 0)


def _smooth_barrier(value, width):
    """Smooth residual of value >= 0: about value below -width, about
    -width**2/(4 value) above width. Unlike fmin it has curvature before the
    limit, so a Gauss-Newton step does not overshoot a stiff limit and then
    crawl back with tiny line-search steps."""
    return .5*(value - cs.sqrt(value**2 + width**2))


def _contact_schedule(action, n):
    """Return the stance mask (n x 4) of the control intervals.

    Swing phases are those of spot_motions on its 50-node horizon, rescaled
    to n nodes so that -N refines the same motion."""
    if action == "wheelie":
        swing_ranges = [(20, 50)]
    elif action == "leap":
        swing_ranges = [(15, 35), (30, 45)]
    else:
        swing_ranges = [(20, 30)]
    swing_ranges = [(round(start*n/50), round(stop*n/50)) for start, stop in swing_ranges]
    lifted = CONTACTS[:2] if action in ("wheelie", "jump_on_wall") else CONTACTS
    active = np.ones((n, len(CONTACTS)))
    for index, frame in enumerate(CONTACTS):
        if frame not in lifted:
            continue
        start, stop = swing_ranges[0] if frame in CONTACTS[:2] or action != "leap" else swing_ranges[-1]
        # Swing knots [start, stop) are reached by controls [start-1, stop-1);
        # a swing that reaches the horizon end stays lifted.
        active[start - 1:stop - 1 if stop < n else n, index] = 0.0
    return active, swing_ranges


def main():
    urdf = Path(__file__).resolve().parents[1] / "urdf" / "spot.urdf"
    options = parse_options(nodes=100, iterations=200, dt=None, horizon=2.5, default_urdf=urdf,
                            action_choices=ACTIONS, default_action="jump_up", backend_choices=BACKENDS)
    model = (NativeModel if options.backend == "native" else SymbolicModel)(options.urdf)
    q0 = _initial_configuration(model)
    n, dt = options.nodes, options.dt
    print(f"Executing action: {options.action} ({options.backend} backend)")

    displacement = np.zeros(3)
    quaternion = q0[3:7].copy()
    if options.action in ("jump_forward", "leap"):
        displacement[0] = 2.0
    if options.action == "jump_twist":
        quaternion = np.array([0.0, 0.0, 0.8509035, 0.525322])
    schedule, swing_ranges = _contact_schedule(options.action, n)

    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(dt)
    q = problem.createStateVariable("q", model.nq)
    velocity = problem.createStateVariable("velocity", model.nv)
    tau = problem.createInputVariable("tau", model.na)
    active = problem.createParameter("contact_active", len(CONTACTS))
    for node in range(n):
        active.assign(schedule[node], nodes=node)
    active.assign(schedule[-1], nodes=n)
    problem.setInitialState(np.r_[q0, np.zeros(model.nv)])
    q.setInitialGuess(q0)
    velocity.setInitialGuess(np.zeros(model.nv))

    tau.setInitialGuess(_equilibrium_torques(model, q0))

    acceleration, forces = model.contact_dynamics(q, velocity, tau, active, 1.0/dt)
    problem.setDiscreteDynamics(cs.vertcat(
        model.integrate(q, dt*velocity + .5*dt**2*acceleration),
        velocity + dt*acceleration))
    # Rest at the final knot. In stance the dynamics fix the contact
    # velocity, J v_N = -dt gamma(q, v), which is quadratic in v: requiring
    # it to vanish too would be a degenerate constraint. Constrain the base
    # velocity and the joints of detached legs; stance leg joints follow.
    free = [model.joint_iq(f"{frame[:2]}_{joint}_joint") - 1
            for index, frame in enumerate(CONTACTS) if not schedule[-1, index]
            for joint in ("haa", "hfe", "kfe")]
    problem.createFinalConstraint("zero_final_velocity", velocity[list(range(6)) + free])

    q_final = q0.copy()
    q_final[:3] += displacement
    q_final[3:7] = quaternion
    if options.action not in ("wheelie", "jump_on_wall"):
        problem.createFinalConstraint("final_base_pose", model.base_error(q_final, q))
        problem.createFinalResidual("final_joint_pose", 1e3*(q[7:] - q_final[7:]))

    for index, frame in enumerate(CONTACTS):
        force = forces[3*index:3*index + 3]
        stance = [node for node in range(n) if schedule[node, index]]
        # Rigid contact preserves the contact velocity rather than removing an
        # impact, so swing feet touch down at rest: the knot that closes a
        # contact has zero foot velocity.
        touchdown = [node for node in range(1, n) if schedule[node, index] and not schedule[node - 1, index]]
        if touchdown:
            problem.createConstraint(f"{frame}_touchdown_velocity", model.foot_velocity(frame, q, velocity),
                                     nodes=touchdown)
        on_wall = frame in CONTACTS[:2] and options.action == "jump_on_wall"
        wall_nodes = range(swing_ranges[0][1] - 1, n) if on_wall else range(0)
        ground = [node for node in stance if node not in wall_nodes]
        problem.createIntermediateResidual(f"{frame}_normal_force", _barrier(force[2] - 25.0), nodes=ground)
        if options.action == "leap":
            start, stop = swing_ranges[0] if frame in CONTACTS[:2] else swing_ranges[-1]
            start_height = _numeric(model.foot_position(frame, q0))[2]
            # iLQR takes equality constraints: clearance is a barrier residual.
            problem.createResidual(f"{frame}_ground_clearance",
                                   1e3*_barrier(model.foot_position(frame, q)[2] - start_height),
                                   nodes=range(start, stop))
        if on_wall:
            angle = -np.pi / 2.0
            rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)],
                                 [0.0, 1.0, 0.0],
                                 [-np.sin(angle), 0.0, np.cos(angle)]])
            friction = np.zeros((5, 3))
            friction[0, 0], friction[0, 2] = 1.0, -np.sqrt(2.0)
            friction[1, 0], friction[1, 2] = -1.0, -np.sqrt(2.0)
            friction[2, 1], friction[2, 2] = 1.0, -np.sqrt(2.0)
            friction[3, 1], friction[3, 2] = -1.0, -np.sqrt(2.0)
            friction[4, 2] = -1.0
            cone = cs.DM(friction @ rotation.T) @ force
            # On the wall the normal force is along the wall normal, not z.
            normal = cs.DM(rotation[:, 2]).T @ force
            problem.createIntermediateResidual(f"{frame}_normal_force_wall", _barrier(normal - 25.0),
                                               nodes=wall_nodes)
            problem.createIntermediateResidual(f"{frame}_wall_friction", _barrier(-cone), nodes=wall_nodes)
            goal = _numeric(model.foot_position(frame, q0)) + np.array([.3, 0.0, .8])
            problem.createFinalConstraint(f"{frame}_wall_target", model.foot_position(frame, q) - goal)

    # Without joint limits the solver can fold a knee past its stop toward a
    # leg singularity, where the rigid-contact KKT system is ill-conditioned:
    # multipliers and merit weights grow by orders of magnitude.
    lower, upper = _joint_limits(options.urdf, model)
    problem.createResidual("joint_limits", 1e2*cs.vertcat(_smooth_barrier(q[7:] - lower, .02),
                                                          _smooth_barrier(upper - q[7:], .02)))
    problem.createIntermediateResidual("min_forces", np.sqrt(3e-3)*forces)
    problem.createIntermediateResidual("min_velocity", velocity)
    problem.createIntermediateResidual("min_torque", 1e-2*tau)

    solver = Solver.make_solver("ilqr", problem, {
        "ilqr.hxx_reg": 0.0,
        "ilqr.regularization": options.regularization,
        "ilqr.max_iter": options.max_iterations,
        "ilqr.n_threads": options.threads,
        "ilqr.constraint_violation_threshold": 1e-6,
    })

    configure_logging(solver, options)
    solver.solve()
    solution = solver.getSolutionDict()
    print(f"Base displacement: {solution['q'][:3, -1] - q0[:3]}")
    _report(model, solution, schedule, dt)
    solver.print_timings()

    if options.visualize:
        from horizon.examples.native.visualization import visualize_robot
        from horizon.robot import NativeRobot
        robot = model.robot if isinstance(model, NativeModel) else NativeRobot(options.urdf)
        trajectory = solution["q"].copy()
        trajectory[3:7] /= np.linalg.norm(trajectory[3:7], axis=0)
        visualize_robot(robot, options.urdf, trajectory, dt, options,
                        contact_frames=CONTACTS, tool_frame=None)
    return 0


def _equilibrium_torques(model, q, stance=None):
    """Minimum-norm joint torques that hold q at rest on four feet.

    At rest the stance acceleration is affine in the torques; probe that map
    and solve for zero acceleration in the least-squares sense."""
    zero = np.zeros(model.nv)
    stance = np.ones(len(CONTACTS)) if stance is None else stance
    acceleration = lambda tau: _numeric(model.contact_dynamics(q, zero, tau, stance, 0.)[0])
    base = acceleration(np.zeros(model.na))
    response = np.column_stack([acceleration(unit) - base for unit in np.eye(model.na)])
    return np.linalg.lstsq(response, -base, rcond=None)[0]


def _report(model, solution, schedule, dt):
    """Contact consistency at the solved knots: stance foot speed, foot drift
    within each stance phase, and the smallest stance normal force."""
    n = schedule.shape[0]
    q, v, tau = solution["q"], solution["velocity"], solution["tau"]
    speed, drift, normal = 0.0, 0.0, np.inf
    for index, frame in enumerate(CONTACTS):
        anchor = None
        for node in range(n + 1):
            # Knots reached through a stance interval are in contact.
            if node > 0 and not schedule[node - 1, index]:
                anchor = None
                continue
            position = _numeric(model.foot_position(frame, q[:, node]))
            anchor = position if anchor is None else anchor
            drift = max(drift, np.linalg.norm(position - anchor))
            speed = max(speed, np.linalg.norm(_numeric(model.foot_velocity(frame, q[:, node], v[:, node]))))
    for node in range(n):
        _, forces = model.contact_dynamics(q[:, node], v[:, node], tau[:, node], schedule[node], 1.0/dt)
        forces = _numeric(forces).reshape(len(CONTACTS), 3)
        normal = min([normal, *forces[schedule[node] > 0, 2]])
    print(f"Stance feet: max speed {speed:.3g} m/s, max drift {1e3*drift:.3g} mm; "
          f"min normal force {normal:.3g} N")


if __name__ == "__main__":
    raise SystemExit(main())
