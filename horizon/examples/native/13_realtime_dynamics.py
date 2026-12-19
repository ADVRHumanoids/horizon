"""Real-time iteration MPC with whole-body dynamics and unilateral contacts.

Lesson 12's controller, with lesson 10's model: the state is configuration and
velocity, the controls are generalized acceleration and the four foot forces.
Each node constrains the floating-base rows of inverse dynamics (the base has
no actuators) and the foot positions (the feet stay put). Bounds keep every
normal force nonnegative, so the feet can push on the ground but not pull on
it, and a cost keeps a load margin above that: reaching far, the controller
gives up tracking before it would need a foot to anchor the robot.

The posture pulls towards a per-node reference: the initial pose moved, each
tick, into the null space of the feet and tool (the closest pose, in the
posture weights, that keeps them where the plan has them). The posture then
recovers a natural stance without fighting the tracking, and needs no
derivative of the projection: the reference is a parameter.

The reference is the same circle, or with ``--interactive`` a Viser gizmo;
green arrows show the applied contact forces.
"""

import time

import casadi as cs
import numpy as np

from horizon.examples.native import mpc
from horizon.examples.native.support import (
    contact_equilibrium,
    parse_options,
    standing_configuration,
)
from horizon.collision import CollisionSpheres, self_collision_pairs
from horizon.problem import Problem
from horizon.robot import NativeRobot
from horizon.solvers import Solver, pyilqr

CONTACTS = [f"contact_{i}" for i in range(1, 5)]
TOOL = "dagana_1_base"


def posture_weights(options, robot):
    """Tangent-space posture weights: none on the floating base (with the feet
    fixed, the leg joints determine it), stiffer legs than arm, so the light
    arm does the reaching and the heavy base stays put."""
    weights = np.full(robot.nv, options.posture_weight)
    weights[:6] = 0.
    weights[6:18] *= options.leg_posture_scale  # four 3-joint legs follow the base
    return weights


def posture_reference(robot, q0, weights, plan):
    """Per-node posture targets: q0 projected from each planned configuration
    into the motions that keep the feet and tool still.

    One weighted least-norm step from q: min |W (q ⊕ step) ⊖ q0| s.t. J step = 0,
    with J the stacked feet and tool position Jacobians. The metric must be the
    posture weights: unweighted, an error like "base shifted, legs bent to
    compensate" lies mostly along the feet Jacobian rows and would be projected
    away. The base gets a small metric weight, since its posture weight is 0.
    """
    inverse = 1/np.maximum(weights, .1)**2
    columns = []
    for configuration in plan.T:
        jacobian = np.vstack([np.asarray(robot.jacobian(frame, configuration))[:3]
                              for frame in CONTACTS + [TOOL]])
        error = np.asarray(robot.difference(configuration, q0)).ravel()
        damping = 1e-4*np.eye(jacobian.shape[0])
        step = error - inverse*(jacobian.T @ np.linalg.solve(
            (jacobian*inverse) @ jacobian.T + damping, jacobian @ error))
        columns.append(np.asarray(robot.integrate(configuration, step)).ravel())
    return np.stack(columns, axis=1)


def build(options, robot, q0, force0, geometry):
    n, dt = options.nodes, options.dt
    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createStateVariable("v", robot.nv)
    a = problem.createInputVariable("a", robot.nv)
    f = problem.createInputVariable("f", 3*len(CONTACTS))
    q.setInitialGuess(q0)
    v.setInitialGuess(np.zeros(robot.nv))
    a.setInitialGuess(np.zeros(robot.nv))
    f.setInitialGuess(force0)

    # Joint position and speed limits, as before.
    q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    v.setBounds(-np.ones(robot.nv), np.ones(robot.nv))
    # The initial state is a node-0 bound: set it after the limits.
    problem.setInitialState(np.r_[q0, np.zeros(robot.nv)])

    # Unilateral contacts: the normal (world z) force cannot pull. This is
    # physics, so it is a bound; the load margin below is a preference.
    lower = np.full(3*len(CONTACTS), -np.inf)
    if not options.bilateral:
        lower[2::3] = 0.
    f.setBounds(lower, np.full(3*len(CONTACTS), np.inf))
    # Every bound through iLQR's augmented Lagrangian (penalty weight from 100).
    problem.enforce_bounds("auglag", weight=100.)

    # Semi-implicit (symplectic) Euler: update the velocity, then move the
    # configuration on its manifold with the new velocity. Averaging old and
    # new velocity instead (q + dt v + dt^2/2 a) has a null mode: v flipping
    # sign every node leaves q unchanged while its accelerations act in the
    # dynamics, and the optimizer exploits it as motionless chatter.
    problem.setDiscreteDynamics(cs.vertcat(robot.integrate(q, dt*(v + dt*a)), v + dt*a))

    # Inverse dynamics with the foot forces: the six floating-base rows have no
    # actuator, so they must vanish. The joint rows are the motor torques.
    generalized = robot.inverseDynamics(q, v, a, f, CONTACTS)
    problem.constraint("underactuation", generalized[:6], nodes="running")

    # Feet stay put, constrained at position level as in lesson 12. The
    # integrator moves q[k+1] by dt**2 a[k], so each node's foot positions
    # act directly on the previous acceleration; errors cannot accumulate as
    # they do with an acceleration-level contact constraint. Dividing by dt**2
    # puts the constraint in acceleration units, like the dynamics rows: its
    # input Jacobian is then O(1) instead of O(dt**2), which the constrained
    # backward pass needs at short time steps (it fails at dt = 0.02 without).
    positions = robot.framePositions(CONTACTS, q)
    feet0 = np.asarray(robot.framePositions(CONTACTS, q0))
    problem.constraint("feet", cs.vertcat(*[(positions[:, i] - feet0[:, i])/dt**2
                                            for i in range(len(CONTACTS))]),
                       nodes=range(1, n+1))

    # Tool tracking with a per-node target, as in lesson 12.
    tool = robot.framePositions([TOOL], q)[:, 0]
    tool0 = np.asarray(robot.framePositions([TOOL], q0)).ravel()
    target = problem.createParameter("tool_target", 3)
    target.assign(np.tile(tool0[:, None], (1, n+1)))
    # Running terms integrate over time; the final node counts as one more
    # interval (weight times sqrt(dt)).
    problem.residual("track", tool - target, weight=options.track_weight, over=range(1, n))
    problem.residual("track_final", tool - target, weight=options.track_weight*np.sqrt(dt), at="final")
    # Posture towards a per-node reference set by the control loop (see
    # posture_reference); it starts at q0.
    reference = problem.createParameter("posture_reference", robot.nq)
    reference.assign(np.tile(q0[:, None], (1, n+1)))
    weights = posture_weights(options, robot)
    posture = weights*robot.difference(reference, q)
    # (the posture weights are relative: they are also posture_reference's metric)
    problem.residual("posture", posture, weight=1.4, over=range(1, n))
    problem.residual("posture_final", posture, weight=1.4*np.sqrt(dt), at="final")

    # Regularization: velocity, acceleration, and forces about the standing
    # equilibrium. The velocity weight is uniform: it acts as viscosity, and
    # a costlier base makes the posture crawl back after an excursion (the
    # posture weights, not the motion costs, decide that the arm reaches).
    # Acceleration is not free: with the force bounds active, fast swings of
    # the free arm would otherwise buy balance through inertia.
    problem.residual("velocity", v, weight=.07, over=range(1, n))
    problem.residual("velocity_final", v, weight=.07*np.sqrt(dt), at="final")
    problem.residual("acceleration", a, weight=options.acceleration_weight)
    problem.residual("forces", f - force0, weight=.0014)

    # Keep every foot loaded by a margin, as a cost on the shortfall. As a
    # hard bound the margin can become infeasible (a joint at its limit can
    # pin the load distribution), and the solver then stalls on it.
    if not options.bilateral and options.min_normal_force > 0:
        problem.inequality("load_margin", f[2::3], lower=options.min_normal_force, over=range(n),
                           enforce="penalty", weight=options.margin_weight)

    # End every plan at rest. Without it the 1 s horizon is myopic: when no
    # balanced posture reaches the target, momentum at the horizon end is
    # free, and the controller keeps the robot swinging instead of settling.
    problem.residual("terminal_velocity", v, weight=options.terminal_velocity_weight, at="final")

    # Self-collision on the configuration block of the (q, v) state.
    collision = robot.raw.deviceCollisionCost(
        spheres=geometry.native, pairs=self_collision_pairs(geometry, disabled_pairs=options.policy),
        weight=10000., margin=.01, smoothing=.001, state_size=robot.nq + robot.nv)
    problem.device_cost("self_collision", collision, robot=robot, q=q, weight=1/(n*dt), over=range(n))
    problem.device_cost("self_collision_final", collision, robot=robot, q=q, weight=1., at="final")

    solver = Solver.make_solver(type="ilqr", prb=problem, opts={
        "ilqr.max_iter": options.max_iterations, "ilqr.n_threads": options.threads,
        "ilqr.enable_gn": True, "ilqr.merit_der_threshold": 1e-7, "ilqr.huu_reg": 0.0,
        "ilqr.hxx_reg": 10.0, "ilqr.hxx_reg_growth_factor": 10.0,
        # Keep some damping: decaying to zero lets full Newton steps on a
        # continuously changing problem drift the plan's tail off the foot
        # constraints until it diverges (1e-2 is not enough under fast drags;
        # 1 costs circle tracking).
        "ilqr.hxx_reg_base": .1,
        "ilqr.merit_weights": "node",
        "ilqr.constr_decomp_type": "qr", "ilqr.constraint_violation_threshold": 1e-7,
        "ilqr.defect_norm_threshold": 1e-7,
        "ilqr.exact_residual_hessian": ["track", "track_final"],
        "ilqr.rti": True})

    solver.set_iteration_callback(lambda _: True)
    return problem, solver, (q, v, a, f), target, reference, weights, tool0


def run(options):
    urdf = options.urdf
    robot = NativeRobot(urdf)
    q0 = np.asarray(standing_configuration(robot, collision_free=False)).ravel()
    selection = np.eye(robot.nv)[:, 6:]
    force0 = contact_equilibrium(robot=robot, q=q0, contacts=CONTACTS,
                                 selection=selection)[selection.shape[1]:]
    geometry = CollisionSpheres.from_urdf(urdf)
    problem, solver, (q, v, a, f), target, reference, weights, tool0 = build(
        options, robot, q0, force0, geometry)
    n, dt = options.nodes, options.dt
    feet0 = np.asarray(robot.framePositions(CONTACTS, q0)).T

    tool = lambda state: np.asarray(robot.framePositions([TOOL], state)).ravel()
    interactive = options.interactive
    viewer = None
    if options.visualize or interactive:
        viewer = mpc.LiveViewer(robot, urdf, options, q0, tool0 + mpc.TargetReference.CENTER, CONTACTS)
    horizon_targets = mpc.TargetReference(tool0, n, dt, options, viewer)

    # Converge once from rest, then hand over to the per-tick iterations.
    target.assign(horizon_targets(0.))
    solver.solve()
    solver.max_iter = options.iterations_per_tick or (3 if interactive else 1)

    position, velocity, t = q0.copy(), np.zeros(robot.nv), 0.
    log, timings, normal, underactuation = [], [], [], []
    duration = np.inf if interactive and not options.visualization_seconds else (
        options.visualization_seconds if interactive else options.duration)
    started = time.monotonic()
    try:
        while t < duration - 1e-9:
            s = solver.getSolutionDict()
            acceleration, force = s["a"][:, 0], s["f"][:, 0]
            normal.append(force[2::3].min())
            underactuation.append(np.abs(np.asarray(robot.inverseDynamics(
                position, velocity, acceleration, force, CONTACTS)).ravel()[:6]).max())

            # Simulated robot: apply the first acceleration with the model's
            # own integrator.
            velocity = velocity + dt*acceleration
            position = np.asarray(robot.integrate(position, dt*velocity)).ravel()
            t += dt

            # Shift the warm start by one node and set the new initial state.
            shift = lambda trajectory: np.column_stack((trajectory[:, 1:], trajectory[:, -1]))
            plan = np.column_stack((position, s["q"][:, 2:], s["q"][:, -1]))
            q.setInitialGuess(plan)
            v.setInitialGuess(np.column_stack((velocity, s["v"][:, 2:], s["v"][:, -1])))
            a.setInitialGuess(shift(s["a"]))
            f.setInitialGuess(shift(s["f"]))
            problem.setInitialState(np.r_[position, velocity])
            targets = horizon_targets(t, tool(position))
            target.assign(targets)
            reference.assign(posture_reference(robot, q0, weights, plan))

            tick = time.perf_counter()
            solver.solve()
            timings.append(time.perf_counter() - tick)

            feet = np.asarray(robot.framePositions(CONTACTS, position)).T
            log.append((t, np.linalg.norm(tool(position) - targets[:, 0]), np.abs(feet - feet0).max()))
            if viewer is not None and viewer.draw_due(started, t):
                prediction = np.array([tool(x) for x in solver.getSolutionDict()["q"].T])
                viewer.update(position, targets[:, 0], prediction,
                              f"t = {t:.2f} s · tool error {100*log[-1][1]:.1f} cm · "
                              f"min normal force {normal[-1]:.0f} N · solve {1e3*timings[-1]:.1f} ms",
                              forces=force)
            if viewer is not None:
                viewer.pace(started, t)
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    if not log:
        return 0
    tracking, drift = mpc.report(log, timings, dt, options.settle)
    print(f"Applied forces: min normal {min(normal):.1f} N "
          f"({'bilateral' if options.bilateral else f'bound 0 N, margin {options.min_normal_force:g} N'}); "
          f"floating-base dynamics residual max {max(underactuation):.2g}")
    if interactive:
        return 0
    feasible = options.bilateral or min(normal) > options.min_normal_force - 1
    return 0 if (tracking.size and tracking.max() < .03 and drift.max() < 1e-3
                 and max(underactuation) < 1e-3 and feasible) else 1


def main():
    def configure(parser):
        mpc.add_options(parser, track_weight=40.)
        parser.add_argument("--leg-posture-scale", type=float, default=3.,
                            help="leg joint posture weight relative to the arm: stiffer legs keep the "
                                 "heavy base still and let the arm reach (10 lags fast targets)")
        parser.add_argument("--min-normal-force", type=float, default=30.,
                            help="load margin [N] each foot's normal force is kept above, as a cost "
                                 "(the hard bound is 0): no foot balances on the tipping edge")
        parser.add_argument("--margin-weight", type=float, default=1.4,
                            help="weight of the load margin shortfall [1/N]")
        parser.add_argument("--acceleration-weight", type=float, default=.04,
                            help="generalized acceleration regularization weight")
        parser.add_argument("--terminal-velocity-weight", type=float, default=10.,
                            help="weight of the zero-velocity residual at the horizon end")
        parser.add_argument("--bilateral", action="store_true",
                            help="drop the normal force bounds, letting feet pull on the ground")
        # One iteration per tick at 50 Hz: each tick absorbs a smaller change
        # than at 20 Hz, so the controller settles where three iterations at
        # 20 Hz still jitter. N = 25 (0.5 s) fits the 20 ms budget; N = 50
        # does not, and diverges on out-of-reach targets.
        # Posture at 1: the projected reference keeps it from fighting the
        # tracking; higher weights unload a foot on far reaches.
        parser.set_defaults(iterations_per_tick=1, posture_weight=1.)
    # Four workers parallelize the per-node dynamics derivatives.
    options = parse_options(nodes=25, iterations=150, dt=.02, configure=configure, threads=4)
    with pyilqr.KokkosRuntime():
        try:
            return run(options)
        except RuntimeError as error:
            # run() has released the solver; Kokkos is finalized on exit.
            print(f"Solver failed: {error}")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
