"""Kinematic whole-body reaching benchmark: Kyon, fixed feet, obstacles.

Each case asks the left gripper (dagana_1_base) to reach a target in a scene
of primitive obstacles over a ground plane, starting from rest at the standing
pose. Every solver sees the same transcription:

  state q, input v, q+ = q (+) dt v       (kinematic, floating base)
  feet fixed                              (equality, every node)
  |v| <= 1, joint limits                  (variable bounds)
  self-collision clearance >= .02         (arm/gripper sphere pairs)
  environment clearance >= .03            (spheres vs. scene SDF incl. ground;
                                           lower legs and feet blacklisted)
  CoM inside the shrunk support polygon   (quasi-static stability)
  minimize effort + posture + final tool error (least squares)

Inequalities are either soft (squared hinge residuals, the only option iLQR
accepts) or hard (IPOPT bound constraints). The final tool error is always a
residual, so unreachable targets remain well posed.

--model dynamic replaces the kinematics with whole-body dynamics: state
(q, v), input (a, f), semi-implicit Euler, underactuation (base rows of the
inverse dynamics), unilateral normal forces and a friction cone (softplus
penalty for iLQR, smoothing BENCH_FS newtons), and rest at the final node.

iLQR treats the variable bounds as a pure quadratic penalty (rho = 1e3, no
multiplier updates): fastest by wall time, with bound overshoot ~1 mrad. The
augmented Lagrangian (BENCH_ILQR_OPTS='{"ilqr.enable_auglag": true}') meets
the bounds exactly, 5-15% slower. Solver "ilqr_step" adds collision step
control (ilqr.collision_step_tau).

Run the suite (each solve in its own process, with a timeout):
  python reaching_benchmark.py [--cases ...] [--solvers ...] [--jobs 4] [--json out.json]
Show one case:
  python reaching_benchmark.py --single shelf_slot ipopt_hard --visualize
Save every trajectory, then browse them in Viser (case and solver selectors):
  python reaching_benchmark.py --solvers ilqr ipopt_soft --save results --view
  python reaching_benchmark.py --view results          # a saved run, no solving
"""
import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "cpp"
URDF = ROOT / "tests/data/kyon_full_spheres.urdf"
POLICY = ROOT / "tests/data/kyon_full_disabled_collisions.json"
TOOL = "dagana_1_base"
FEET = [f"contact_{i}" for i in range(1, 5)]
ARM_LINKS = ("shoulder", "elbow", "wrist", "dagana")
# Environment blacklist: the lower legs and feet stand on the ground plane.
GROUND_LINKS = tuple(f"knee_pitch_{i}_link" for i in range(1, 5)) + tuple(FEET)

SELF_MARGIN, ENV_MARGIN, COM_MARGIN = .02, .03, .05
# Self clearances are aggregated per link pair by a smooth minimum (KS):
# 3234 sphere pairs per node as hard constraints exhaust IPOPT's linear solver
# (MUMPS asked for 8.6 GB). KS never exceeds the minimum and underestimates
# it by at most log(pairs)/KS_SHARPNESS (2 cm for 81 pairs), usually far less.
KS_SHARPNESS = 200.
# Soft collisions (Kokkos batched cost): .5 w sum(s softplus((margin-d)/s))^2.
COLLISION_WEIGHT, SMOOTHING = 1e4, .005
# Regularization of the redundant directions: joint velocity (effort) and
# joint posture towards the start, both per node.
EFFORT_WEIGHT, POSTURE_WEIGHT = .5, 1.
# "kinematic": state q, input v, CoM inside the support polygon.
# "dynamic": state (q, v), inputs (a, foot forces f), whole-body dynamics
# through the unactuated base rows, unilateral normal forces instead of CoM.
MODEL = "kinematic"
ACCELERATION_WEIGHT = float(os.environ.get("BENCH_AW", .03))
# Regularizes the internal foot forces (12 forces, 6 base-wrench rows): with
# 1e-3 that nullspace is flat and the friction hinges crawl across it.
FORCE_WEIGHT = float(os.environ.get("BENCH_FR", 3e-2))
TERMINAL_VELOCITY_WEIGHT = float(os.environ.get("BENCH_TV", 10.))
# Terminal rest as a constraint v_N = 0 instead of the weighted residual.
TERMINAL_REST = bool(int(os.environ.get("BENCH_REST", 1)))
# Friction cone |f_t| <= mu f_z, with |f_t| smoothed as sqrt(|f_t|^2 + eps^2) - eps
# (differentiable at an idle foot, zero at zero force).
FRICTION, FRICTION_EPS = .5, 1.
# Lower bound on every foot's normal force (keeps each foot loaded) [N].
MIN_NORMAL_FORCE = float(os.environ.get("BENCH_FMIN", 0.))
FRICTION_WEIGHT = float(os.environ.get("BENCH_FW", 10.))  # 0 disables the cone
FRICTION_SMOOTHING = float(os.environ.get("BENCH_FS", 1.))  # [N], 0: plain hinge


# ---------------------------------------------------------------- scenes ---
@dataclass
class Case:
    target: tuple
    obstacles: list = field(default_factory=list)  # (kind, kwargs) for horizon.collision
    reachable: bool = True
    note: str = ""
    start: str = "ready"  # or "folded": arms crossed, elbows 3 cm apart


def start_configuration(robot, start):
    """'ready': arms forward and apart (6.6 cm minimum arm clearance);
    'folded': standing_configuration(collision_free=True), arms crossed."""
    from horizon.examples.native.support import standing_configuration
    if start == "folded":
        return standing_configuration(robot, collision_free=True)
    q = standing_configuration(robot, collision_free=False)
    for arm, sign in ((1, 1), (2, -1)):
        q[robot.joint_iq(f"shoulder_yaw_{arm}")] = 0.
        q[robot.joint_iq(f"shoulder_pitch_{arm}")] = sign*1.
    return q


def _box(lower, upper):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    return ("Box", dict(center=(lower+upper)/2, size=upper-lower))


CASES = {
    "free_near": Case((.55, .05, .85), note="short move, free space"),
    "folded_near": Case((.55, .05, .85), start="folded", note="free_near from crossed arms"),
    "free_floor": Case((.75, -.02, .15), note="pick from the floor in front (lesson 11)"),
    "free_high": Case((.5, .2, 1.6), note="reach up"),
    "side": Case((.1, .85, .7), note="lateral reach, CoM margin likely active"),
    "behind": Case((-.5, .45, .9), note="reach behind the shoulder"),
    "table_far": Case((.95, 0., .85), [_box((.6, -.5, 0.), (1.3, .5, .7))],
                      note="far across a table top, stability-limited"),
    "shelf_slot": Case((.85, .05, .67), [_box((.65, -.4, .45), (1.05, .4, .5)),
                                        _box((.65, -.4, .85), (1.05, .4, .9)),
                                        _box((1.05, -.4, 0.), (1.1, .4, 1.2))],
                       note="into a 35 cm shelf slot"),
    # The pillar starts 7 cm from the gripper (at x = .6 the start pose was in collision).
    "pillar": Case((.95, .25, .9), [("Cylinder", dict(center=(.72, .2, .8), radius=.07, length=1.6))],
                   note="behind a pillar on the direct route"),
    # The bar clears the pelvis by 7.5 cm at the start (5 mm at x = .55).
    "under_bar": Case((.9, 0., .4), [_box((.62, -.8, .75), (.72, .8, .85))],
                      note="dip under a horizontal bar"),
    "unreachable": Case((1.6, 0., .9), reachable=False, note="beyond reach: least squares"),
}

SOLVERS = {
    # Lesson 11's tuning: Gauss-Newton, AL bounds, node merit weights.
    "ilqr": ("ilqr", "soft", {}),
    # Collision step control: no pair closes more than 90% of (clearance +
    # 5 mm) per step, so steps cannot pass through the body or obstacles.
    "ilqr_step": ("ilqr", "soft", {"ilqr.collision_step_tau": .9, "ilqr.collision_step_allowance": .005}),
    "ilqr_exact": ("ilqr", "soft", {"ilqr.exact_residual_hessian": ["target"],
                                    "ilqr.second_order_correction": True}),
    "ilqr_lm": ("ilqr", "soft", {"ilqr.globalization": "lm_merit", "ilqr.merit_weights": "global"}),
    "ilqr_filter": ("ilqr", "soft", {"ilqr.globalization": "filter_sqp", "ilqr.merit_weights": "global"}),
    "ipopt_soft": ("ipopt", "soft", {}),
    "ipopt_hard": ("ipopt", "hard", {}),
    # Gauss-Newton drops the constraint curvature; quasi-Newton keeps an estimate.
    "ipopt_hard_lbfgs": ("ipopt", "hard", {"ipopt.hessian_approximation": "limited-memory"}),
}

ILQR_BASE = {
    "ilqr.enable_gn": True, "ilqr.merit_der_threshold": 1e-7, "ilqr.huu_reg": 0.0,
    "ilqr.globalization": "legacy", "ilqr.merit_weights": "node",
    "ilqr.hxx_reg_growth_factor": 10.0, "ilqr.constr_decomp_type": "qr",
    "ilqr.constraint_violation_threshold": 1e-7, "ilqr.defect_norm_threshold": 1e-7,
    # Bounds as a pure quadratic penalty: on this suite it matches or beats
    # the augmented Lagrangian (whose outer loop stalled near active joint
    # limits) and leaves at most ~1.4 mrad joint-limit and 0.3% speed excess.
    # Stiffer penalties (1e4, 1e5) are slower and start failing cases.
    "ilqr.enable_auglag": False, "ilqr.rho_base": 1000.0,
}
# Experiment hook: extra iLQR options for every iLQR solver (JSON).
ILQR_BASE.update(json.loads(os.environ.get("BENCH_ILQR_OPTS", "{}")))
IPOPT_BASE = {"ipopt.print_level": 0, "print_time": 0, "ipopt.tol": 1e-6,
              "ipopt.constr_viol_tol": 1e-7, "ipopt.max_cpu_time": 1e4}


def _sdf(case):
    from horizon import collision
    objects = [collision.Box(center=(0., 0., -.25), size=(6., 6., .5))]  # ground
    objects += [getattr(collision, kind)(**kwargs) for kind, kwargs in case.obstacles]
    return collision.build_sdf(objects, bounds=((-1.4, -1.6, -.3), (2.2, 1.6, 2.2)), voxel_size=.02)


def _geometry(robot):
    from horizon.collision import CollisionSpheres, self_collision_pairs
    full = CollisionSpheres.from_urdf(URDF)
    # Environment: every sphere but the lower legs and feet, which stand on the
    # ground plane (part of the scene SDF). Self pairs keep those between an arm and another body part: the legs and
    # pelvis cannot reach each other with fixed feet, and joint limits keep an
    # arm clear of itself (its elbow and wrist spheres start 1 cm apart).
    upper = full.excluding(GROUND_LINKS)

    def part(link):
        if link.startswith(ARM_LINKS):
            return "arm_1" if "_1" in link else "arm_2"
        return link

    pairs = [(i, j) for i, j in self_collision_pairs(full, disabled_pairs=POLICY)
             if part(full.spheres[i][0]).startswith("arm") | part(full.spheres[j][0]).startswith("arm")
             and part(full.spheres[i][0]) != part(full.spheres[j][0])]
    return full, upper, pairs


def _self_clearance(robot, q, geometry, pairs):
    from horizon.collision import _clearance
    return _clearance(robot, q, geometry, pairs, None, ("benchmark_self", tuple(pairs)))


def _link_groups(geometry, pairs):
    groups = {}
    for index, (i, j) in enumerate(pairs):
        groups.setdefault(tuple(sorted((geometry.spheres[i][0], geometry.spheres[j][0]))), []).append(index)
    return list(groups.values())


def _soft_minimum(values, groups, sharpness=KS_SHARPNESS):
    """Per-group smooth minimum -log(sum(exp(-k d)))/k, shifted by the exact
    minimum for numerical range (the shift's derivative cancels)."""
    import casadi as cs
    result = []
    for group in groups:
        d = values[group]
        m = cs.mmin(d)
        result.append(m - cs.log(cs.sum1(cs.exp(-sharpness*(d - m))))/sharpness)
    return cs.vertcat(*result)


class BatchedCostNode:
    """One node of a Kokkos DeviceCollisionCost as a scalar CasADi function of q,
    so IPOPT minimizes exactly what iLQR's batched cost adds at that node.

    The cost returns tangent gradients and Gauss-Newton Hessians; IPOPT works
    in coordinates. With D(q) = d difference(q, q')/dq' at q' = q, the
    coordinate gradient is g D and the Gauss-Newton Hessian D' H D.
    """

    def __init__(self, cost, robot, name, scale=1.):
        import casadi as cs
        self.cost, self.robot, self.scale = cost, robot, scale
        self.nq, self.nv = robot.nq, robot.nv
        rows, cols = np.triu_indices(self.nv)
        self._rows, self._cols = rows, cols
        node = self

        class Value(cs.Callback):
            def __init__(self):
                cs.Callback.__init__(self)
                self.construct(name, {"enable_fd": False})
            def get_n_in(self): return 1
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return cs.Sparsity.dense(node.nq, 1)
            def get_sparsity_out(self, i): return cs.Sparsity.dense(1, 1)
            def eval(self, args):
                return [node._evaluate(args[0], False)[0]]
            def has_jacobian(self): return True
            def get_jacobian(self, jname, inames, onames, opts):
                self._jacobian = Gradient(jname)
                return self._jacobian

        class Gradient(cs.Callback):  # inputs q, f; output df/dq (1 x nq)
            def __init__(self, jname):
                cs.Callback.__init__(self)
                self.construct(jname, {"enable_fd": False})
            def get_n_in(self): return 2
            def get_n_out(self): return 1
            def get_sparsity_in(self, i): return cs.Sparsity.dense(node.nq, 1) if i == 0 else cs.Sparsity.dense(1, 1)
            def get_sparsity_out(self, i): return cs.Sparsity.dense(1, node.nq)
            def eval(self, args):
                return [node._evaluate(args[0], True)[1]]
            def has_jacobian(self): return True
            def get_jacobian(self, jname, inames, onames, opts):
                self._hessian = Hessian(jname)
                return self._hessian

        class Hessian(cs.Callback):  # inputs q, f, g; outputs dg/dq, dg/df
            def __init__(self, jname):
                cs.Callback.__init__(self)
                self.construct(jname, {"enable_fd": False})
            def get_n_in(self): return 3
            def get_n_out(self): return 2
            def get_sparsity_in(self, i):
                return [cs.Sparsity.dense(node.nq, 1), cs.Sparsity.dense(1, 1), cs.Sparsity.dense(1, node.nq)][i]
            def get_sparsity_out(self, i):
                return cs.Sparsity.dense(node.nq, node.nq) if i == 0 else cs.Sparsity(node.nq, 1)
            def eval(self, args):
                return [node._evaluate(args[0], True)[2], cs.DM(node.nq, 1)]

        self.function = Value()

    def _evaluate(self, q, derivatives):
        # IPOPT iterates need not keep the base quaternion (q[3:7]) unit:
        # evaluate at the normalized configuration, chain through normalization.
        q = np.asarray(q, float).reshape(-1).copy()
        norm = np.linalg.norm(q[3:7])
        q[3:7] /= norm
        result = self.cost.evaluate(q[:, None], derivatives)
        value = self.scale*float(result[0][0])
        if not derivatives:
            return (value,)
        gradient = self.scale*np.asarray(result[1]).reshape(-1)
        hessian = np.zeros((self.nv, self.nv))
        hessian[self._rows, self._cols] = self.scale*np.asarray(result[2]).reshape(-1)
        hessian = hessian + np.triu(hessian, 1).T
        D = self.robot.difference_jacobian(q)
        D[:, 3:7] = D[:, 3:7] @ ((np.eye(4) - np.outer(q[3:7], q[3:7]))/norm)
        return value, (gradient @ D)[None, :], D.T @ hessian @ D


def _difference_jacobian(robot):
    """d difference(q, q')/dq' at q' = q, from the native difference function."""
    neutral = robot.configuration_space.neutral()
    robot.difference(neutral, neutral)
    function = next(f for key, f in robot._functions.items() if key[0] == "difference")
    def jacobian(q):
        return np.asarray(function.native.jacobian(np.r_[q, q]))[:, robot.nq:]
    return jacobian


def _support(robot, q0):
    """CoM xy constraints A c <= b: the feet rectangle shrunk by COM_MARGIN."""
    feet = np.asarray(robot.framePositions(FEET, q0))[:2]
    lower, upper = feet.min(axis=1), feet.max(axis=1)
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
    b = np.r_[upper[0], -lower[0], upper[1], -lower[1]]
    return A, b


# ---------------------------------------------------------------- problem ---
def build(case, backend, formulation, nodes, horizon):
    if MODEL == "dynamic":
        return build_dynamic(case, backend, formulation, nodes, horizon)
    import casadi as cs
    from horizon.collision import environment_collision
    from horizon.problem import Problem
    from horizon.robot import NativeRobot

    robot = NativeRobot(URDF)
    q0 = start_configuration(robot, case.start)
    full, upper, pairs = _geometry(robot)
    sdf = _sdf(case)
    n, dt = nodes, horizon/nodes

    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createInputVariable("v", robot.nv)
    q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    v.setBounds(-np.ones(robot.nv), np.ones(robot.nv))
    problem.setInitialState(q0)
    q.setInitialGuess(q0)
    problem.setDiscreteDynamics(robot.integrate(q, problem.getDt()*v))

    frames = FEET + [TOOL]
    points = robot.framePositions(frames, q)
    feet0 = np.asarray(robot.framePositions(FEET, q0)).T
    problem.createConstraint("feet", cs.vertcat(*[points[:, i]-feet0[i] for i in range(4)]),
                             nodes=range(1, n+1))

    effort = np.ones(robot.nv)
    effort[:6] = 10.
    problem.createIntermediateResidual("effort", EFFORT_WEIGHT*effort*v/np.sqrt(2*n))
    posture = np.full(robot.nv, POSTURE_WEIGHT)
    posture[:6] = 0.
    problem.createIntermediateResidual("posture", posture*robot.difference(q0, q)/np.sqrt(2*n),
                                       nodes=range(1, n))
    target = problem.createParameter("target", 3)
    target.assign(np.asarray(case.target, float))
    problem.createFinalResidual("target", 100*(points[:, 4]-target)/np.sqrt(2))

    A, b = _support(robot, q0)
    stability = b - A @ robot.comPosition(q)[:2]
    batched = {}
    if formulation == "soft":
        # Collisions: the Kokkos batched costs (smoothed squared hinges over
        # every sphere pair / sphere-SDF query). iLQR adds them natively after
        # the solver is made; IPOPT gets the same functions node by node.
        batched = {
            "self_collision": robot.raw.deviceCollisionCost(
                spheres=full.native, pairs=pairs, weight=COLLISION_WEIGHT,
                margin=SELF_MARGIN, smoothing=SMOOTHING),
            "environment": robot.raw.deviceCollisionCost(
                spheres=upper.native, pairs=[], grid=sdf, weight=COLLISION_WEIGHT,
                margin=ENV_MARGIN, smoothing=SMOOTHING),
        }
        if backend == "ipopt":
            robot.difference_jacobian = _difference_jacobian(robot)
            wrappers = []
            for name, cost in batched.items():
                for k in range(1, n+1):
                    # iLQR minimizes sum_{k<N} l_k/N + l_N: Problem terms are
                    # scaled to match IPOPT, a raw batched cost is not.
                    node = BatchedCostNode(cost, robot, f"{name}_{k}", scale=1/n if k < n else 1.)
                    wrappers.append(node)
                    problem.createCost(f"{name}_{k}", node.function(q), nodes=[k])
            problem._benchmark_wrappers = wrappers  # keep the callbacks alive
        problem.createResidual("stability", 100*cs.fmax(COM_MARGIN - stability, 0), nodes=range(1, n+1))
    else:
        inequalities = {
            "self_collision": (_soft_minimum(_self_clearance(robot, q, full, pairs), _link_groups(full, pairs)),
                               SELF_MARGIN),
            "environment": (environment_collision(robot, q, upper, sdf), ENV_MARGIN),
            "stability": (stability, COM_MARGIN),
        }
        for name, (value, margin) in inequalities.items():
            constraint = problem.createConstraint(name, value, nodes=range(1, n+1))
            constraint.setBounds(np.full(value.shape[0], margin), np.full(value.shape[0], np.inf))
    return robot, problem, (q, v), dict(q0=q0, full=full, upper=upper, pairs=pairs, sdf=sdf,
                                         feet0=feet0, support=(A, b), batched=batched, nodes=n)


def _collision_terms(problem, robot, q, backend, formulation, full, upper, pairs, sdf, n,
                     state_size=0):
    """Soft: Kokkos batched costs (iLQR natively, IPOPT through per-node
    callbacks of q). Hard: smooth-min self and per-sphere environment
    constraints. Returns the batched costs iLQR must register."""
    from horizon.collision import environment_collision
    if formulation != "soft":
        for name, (value, margin) in {
                "self_collision": (_soft_minimum(_self_clearance(robot, q, full, pairs),
                                                 _link_groups(full, pairs)), SELF_MARGIN),
                "environment": (environment_collision(robot, q, upper, sdf), ENV_MARGIN)}.items():
            constraint = problem.createConstraint(name, value, nodes=range(1, n+1))
            constraint.setBounds(np.full(value.shape[0], margin), np.full(value.shape[0], np.inf))
        return {}
    size = state_size if backend == "ilqr" else 0
    batched = {
        "self_collision": robot.raw.deviceCollisionCost(
            spheres=full.native, pairs=pairs, weight=COLLISION_WEIGHT, margin=SELF_MARGIN,
            smoothing=SMOOTHING, state_size=size),
        "environment": robot.raw.deviceCollisionCost(
            spheres=upper.native, pairs=[], grid=sdf, weight=COLLISION_WEIGHT, margin=ENV_MARGIN,
            smoothing=SMOOTHING, state_size=size),
    }
    if backend == "ipopt":
        robot.difference_jacobian = _difference_jacobian(robot)
        wrappers = []
        for name, cost in batched.items():
            for k in range(1, n+1):
                # iLQR minimizes sum_{k<N} l_k/N + l_N: Problem terms are
                # scaled to match IPOPT, a raw batched cost is not.
                node = BatchedCostNode(cost, robot, f"{name}_{k}", scale=1/n if k < n else 1.)
                wrappers.append(node)
                problem.createCost(f"{name}_{k}", node.function(q), nodes=[k])
        problem._benchmark_wrappers = wrappers  # keep the callbacks alive
    return batched


def static_forces(robot, q0):
    from horizon.examples.native.support import contact_equilibrium
    selection = np.eye(robot.nv)[:, 6:]
    return contact_equilibrium(robot, q0, FEET, selection)[selection.shape[1]:]


def build_dynamic(case, backend, formulation, nodes, horizon):
    """Whole-body dynamics with point-foot forces (lesson 13's transcription)."""
    import casadi as cs
    from horizon.problem import Problem
    from horizon.robot import NativeRobot

    robot = NativeRobot(URDF)
    q0 = start_configuration(robot, case.start)
    full, upper, pairs = _geometry(robot)
    sdf = _sdf(case)
    n, dt = nodes, horizon/nodes
    force0 = static_forces(robot, q0)

    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createStateVariable("v", robot.nv)
    a = problem.createInputVariable("a", robot.nv)
    f = problem.createInputVariable("f", 3*len(FEET))
    q.setInitialGuess(q0)
    f.setInitialGuess(force0)
    q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    v.setBounds(-np.ones(robot.nv), np.ones(robot.nv))
    problem.setInitialState(np.r_[q0, np.zeros(robot.nv)])
    # Unilateral contacts replace the quasi-static CoM condition.
    lower = np.full(3*len(FEET), -np.inf)
    lower[2::3] = MIN_NORMAL_FORCE
    f.setBounds(lower, np.full(3*len(FEET), np.inf))
    # Semi-implicit Euler, as in lesson 13.
    problem.setDiscreteDynamics(cs.vertcat(robot.integrate(q, dt*(v + dt*a)), v + dt*a))
    # Friction cone per foot: soft for iLQR (smoothed hinge), hard for IPOPT.
    cone = cs.vertcat(*[FRICTION*f[3*i+2] - (cs.sqrt(f[3*i]**2 + f[3*i+1]**2 + FRICTION_EPS**2) - FRICTION_EPS)
                        for i in range(len(FEET))])
    if formulation == "soft" and FRICTION_WEIGHT > 0:
        # A plain hinge gives Gauss-Newton no curvature for a foot inside its
        # cone, so steps overshoot the cone and the line search crawls (the
        # whole tail of the pillar solve). Softplus, like the collision
        # costs, builds curvature before the boundary. 0 keeps the hinge.
        if FRICTION_SMOOTHING > 0:
            # s softplus(-cone / s), linear beyond 30 s to avoid overflow.
            z = -cone/FRICTION_SMOOTHING
            shortfall = FRICTION_SMOOTHING*cs.if_else(z > 30, z, cs.log1p(cs.exp(cs.fmin(z, 30))))
        else:
            shortfall = cs.fmax(0, -cone)
        problem.createIntermediateResidual("friction", FRICTION_WEIGHT*shortfall/np.sqrt(2*n))
    elif formulation != "soft":
        constraint = problem.createConstraint("friction", cone, nodes=range(n))
        constraint.setBounds(np.zeros(len(FEET)), np.full(len(FEET), np.inf))
    generalized = robot.inverseDynamics(q, v, a, f, FEET)
    problem.createConstraint("underactuation", generalized[:6], nodes=range(n))
    positions = robot.framePositions(FEET + [TOOL], q)
    feet0 = np.asarray(robot.framePositions(FEET, q0)).T
    # Acceleration units (divided by dt^2), see lesson 13.
    problem.createConstraint("feet", cs.vertcat(*[(positions[:, i] - feet0[i])/dt**2 for i in range(4)]),
                             nodes=range(1, n+1))

    effort = np.ones(robot.nv)
    effort[:6] = 10.
    problem.createResidual("effort", EFFORT_WEIGHT*effort*v/np.sqrt(2*n), nodes=range(1, n+1))
    posture = np.full(robot.nv, POSTURE_WEIGHT)
    posture[:6] = 0.
    problem.createIntermediateResidual("posture", posture*robot.difference(q0, q)/np.sqrt(2*n),
                                       nodes=range(1, n))
    problem.createIntermediateResidual("acceleration", ACCELERATION_WEIGHT*a/np.sqrt(2*n))
    problem.createIntermediateResidual("forces", FORCE_WEIGHT*(f - force0)/np.sqrt(2*n))
    if TERMINAL_REST:
        # End at rest exactly: an equality the solver projects onto.
        problem.createFinalConstraint("terminal_velocity", v)
    else:
        problem.createFinalResidual("terminal_velocity", TERMINAL_VELOCITY_WEIGHT*v/np.sqrt(2))
    target = problem.createParameter("target", 3)
    target.assign(np.asarray(case.target, float))
    problem.createFinalResidual("target", 100*(positions[:, 4]-target)/np.sqrt(2))

    batched = _collision_terms(problem, robot, q, backend, formulation, full, upper, pairs, sdf, n,
                               state_size=robot.nq + robot.nv)
    A, b = _support(robot, q0)
    return robot, problem, (q, v), dict(q0=q0, full=full, upper=upper, pairs=pairs, sdf=sdf,
                                         feet0=feet0, support=(A, b), batched=batched, nodes=n,
                                         force0=force0)


def verify(robot, context, case, qs, vs, horizon, samples=5, accelerations=None, forces=None):
    """Feasibility checked densely along the piecewise-constant-velocity path."""
    from horizon.collision import environment_collision
    full, upper, pairs, sdf = context["full"], context["upper"], context["pairs"], context["sdf"]
    A, b = context["support"]
    dt = horizon/(qs.shape[1]-1)
    # Kinematic: q+ = q (+) dt v. Dynamic (semi-implicit): q+ = q (+) dt (v + dt a).
    steps = vs[:, :qs.shape[1]-1] if accelerations is None else vs[:, :-1] + dt*accelerations
    path = []
    for k in range(steps.shape[1]):
        for s in range(samples):
            path.append(np.asarray(robot.integrate(qs[:, k], dt*s/samples*steps[:, k])).ravel())
    path.append(qs[:, -1])
    env = min(np.min(environment_collision(robot, p, upper, sdf)) for p in path)
    self_ = min(np.min(_self_clearance(robot, p, full, pairs)) for p in path)
    com = min(np.min(b - A @ np.asarray(robot.comPosition(p)).ravel()[:2]) for p in path)
    feet = max(np.max(np.linalg.norm(np.asarray(robot.framePositions(FEET, p)).T - context["feet0"], axis=1))
               for p in qs.T)
    defect = max(np.linalg.norm(robot.difference(np.asarray(robot.integrate(qs[:, k], dt*steps[:, k])).ravel(),
                                                 qs[:, k+1])) for k in range(steps.shape[1]))
    tool = np.asarray(robot.framePositions([TOOL], qs[:, -1])).ravel()
    lower, upper_limit = robot.lower_position_limit, robot.upper_position_limit
    finite = np.isfinite(lower) & np.isfinite(upper_limit)
    limits = max(0., np.max(np.maximum(lower[finite] - qs[finite].T, qs[finite].T - upper_limit[finite])))
    result = dict(tool_error=float(np.linalg.norm(tool - case.target)), env=float(env), self=float(self_),
                  com=float(com), feet=float(feet), defect=float(defect), limits=float(limits),
                  speed=float(np.max(np.abs(vs))),
                  path=float(dt*np.sum(np.linalg.norm(steps[6:], axis=0))))
    if forces is not None:
        normal = forces[2::3]
        tangential = np.hypot(forces[0::3], forces[1::3])
        # The smoothed cone the solvers see (raw cone plus at most eps).
        cone = float(np.max(np.sqrt(tangential**2 + FRICTION_EPS**2) - FRICTION_EPS - FRICTION*normal))
        wrench = max(np.max(np.abs(np.asarray(robot.inverseDynamics(
            qs[:, k], vs[:, k], accelerations[:, k], forces[:, k], FEET)).ravel()[:6]))
            for k in range(forces.shape[1]))
        result.update(fz_min=float(normal.min()), wrench=float(wrench),
                      friction=float(np.max(tangential/np.maximum(normal, 1e-6))), cone=cone,
                      end_speed=float(np.max(np.abs(vs[:, -1]))))
    return result


def run_single(case_name, solver_name, *args, **kwargs):
    from horizon.solvers import pyilqr
    import gc
    runtime = pyilqr.KokkosRuntime()  # the batched costs must not outlive it
    try:
        return _run_single(case_name, solver_name, *args, **kwargs)
    except Exception as exception:  # report, after releasing the costs
        return dict(case=case_name, solver=solver_name, success=False, crashed=True,
                    error=f"{type(exception).__name__}: {exception}")
    finally:
        gc.collect()
        del runtime


def _run_single(case_name, solver_name, nodes, horizon, max_iterations, visualize=False, options=None,
                save=None):
    from horizon.solvers import Solver
    case = CASES[case_name]
    backend, formulation, extra = SOLVERS[solver_name]
    if True:
        robot, problem, (q, v), context = build(case, backend, formulation, nodes, horizon)
        if backend == "ilqr":
            opts = {**ILQR_BASE, "ilqr.max_iter": max_iterations, "ilqr.n_threads": 1, **extra}
        else:
            opts = {**IPOPT_BASE, "ipopt.max_iter": max_iterations, **extra}
        opts.update(options or {})
        built = time.perf_counter()
        solver = Solver.make_solver(type=backend, prb=problem, opts=opts)
        if backend == "ilqr":
            solver.set_iteration_callback(lambda _: True)
            for name, cost in context["batched"].items():
                solver.ilqr.setBatchedCost(list(range(1, context["nodes"]+1)), name, cost)
        setup = time.perf_counter() - built
        started = time.perf_counter()
        error = None
        try:
            converged = bool(solver.solve())
        except Exception as exception:  # a failed solve still leaves its last iterate
            converged, error = False, f"{type(exception).__name__}: {exception}"
        elapsed = time.perf_counter() - started
        accelerations = forces = None
        if backend == "ilqr":
            iterations = len(solver.ilqr.getIterationHistory())
            X, U = np.asarray(solver.ilqr.getStateTrajectory()), np.asarray(solver.ilqr.getInputTrajectory())
            if MODEL == "dynamic":
                qs, vs = X[:robot.nq], X[robot.nq:]
                accelerations, forces = U[:robot.nv], U[robot.nv:]
            else:
                qs, vs = X, U
        else:
            stats = solver.solver.stats()
            iterations = stats.get("iter_count", -1)
            error = error or (None if converged else stats.get("return_status"))
            solution = solver.getSolutionDict()
            qs, vs = solution["q"], solution["v"]
            if MODEL == "dynamic":
                accelerations, forces = np.asarray(solution["a"]), np.asarray(solution["f"])
        result = dict(case=case_name, solver=solver_name, converged=converged, error=error,
                      iterations=int(iterations), time=elapsed, setup=setup)
        result.update(verify(robot, context, case, np.asarray(qs), np.asarray(vs), horizon,
                             accelerations=accelerations, forces=forces))
        result["model"] = MODEL
        result["success"] = success(case, result)
        result.update(nodes=nodes, horizon=horizon)
        if save is not None:
            save = Path(save)
            save.mkdir(parents=True, exist_ok=True)
            label = solver_name + ("-dyn" if MODEL == "dynamic" else "")
            extra = {} if forces is None else dict(a=accelerations, f=forces)
            np.savez(save / f"{case_name}__{label}.npz", q=np.asarray(qs), v=np.asarray(vs), **extra)
            (save / f"{case_name}__{label}.json").write_text(json.dumps(result, indent=1))
        if visualize:
            _visualize(robot, case, context, np.asarray(qs), horizon, options=visualize)
        return result


# Bounds are augmented-Lagrangian in iLQR: a small overshoot is acceptable.
BOUND_TOLERANCE = .1  # speed: relative to the unit limit; joints: radians


def success(case, r):
    # Dynamic: unilateral forces (1 N slack: bounds are augmented-Lagrangian
    # in iLQR) and a consistent base wrench replace the CoM condition.
    balanced = ((r["fz_min"] > MIN_NORMAL_FORCE - 1. and r["cone"] < 1. and r["wrench"] < 1.) if "fz_min" in r
                else r["com"] > -1e-3)
    feasible = (r["env"] > -1e-3 and r["self"] > -1e-3 and balanced and r["feet"] < 1e-3
                and r["defect"] < 1e-4 and r["limits"] < BOUND_TOLERANCE and r["speed"] < 1 + BOUND_TOLERANCE)
    return bool(feasible and (r["tool_error"] < .01 or not case.reachable))


def _visualize(robot, case, context, qs, horizon, options):
    import tempfile
    import trimesh
    from horizon.examples.native.visualization import visualize_robot
    meshes = []
    for kind, kwargs in case.obstacles:
        if kind == "Box":
            meshes.append(trimesh.creation.box(extents=kwargs["size"],
                                               transform=trimesh.transformations.translation_matrix(kwargs["center"])))
        elif kind == "Cylinder":
            meshes.append(trimesh.creation.cylinder(radius=kwargs["radius"], height=kwargs["length"],
                                                    transform=trimesh.transformations.translation_matrix(kwargs["center"])))
    mesh = None
    if meshes:
        mesh = Path(tempfile.mkdtemp(prefix="reaching-")) / "scene.stl"
        trimesh.util.concatenate(meshes).export(mesh)
    visualize_robot(robot, URDF, qs, horizon/(qs.shape[1]-1), options,
                    target=np.asarray(case.target), mesh=mesh)


# ---------------------------------------------------------------- gallery ---
def serve_gallery(directory, host="127.0.0.1", port=8080):
    """Browse the trajectories saved by --save in Viser until interrupted:
    pick a case and a solver, play the motion with its scene, target, tool
    path and result metrics."""
    import tempfile
    import trimesh
    import viser
    import yourdfpy
    from viser.extras import ViserUrdf
    from horizon.examples.native.visualization import _viewer_urdf
    from horizon.robot import NativeRobot

    directory = Path(directory)
    robot = NativeRobot(URDF)
    data = {}
    for path in sorted(directory.glob("*__*.npz")):
        case, solver = path.stem.split("__")
        if case not in CASES:
            continue
        result = json.loads(path.with_suffix(".json").read_text())
        trajectory = np.load(path)["q"]
        tool = np.asarray([np.asarray(robot.framePositions([TOOL], q)).ravel() for q in trajectory.T])
        data[case, solver] = (trajectory, result, tool)
    if not data:
        raise SystemExit(f"no saved trajectories in {directory}")
    cases = [c for c in CASES if any(key[0] == c for key in data)]
    solvers = sorted({key[1] for key in data}, key=lambda s: list(SOLVERS).index(s) if s in SOLVERS else 99)

    server = viser.ViserServer(host=host, port=port)
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/ground", width=4, height=4, cell_size=.2, section_size=1)
    workspace = tempfile.TemporaryDirectory(prefix="reaching-gallery-")
    prepared, base_frame = _viewer_urdf(URDF, workspace.name)
    root = server.scene.add_frame("/robot", show_axes=False)
    urdf = ViserUrdf(server, yourdfpy.URDF.load(prepared, load_meshes=True, build_scene_graph=True),
                     root_node_name="/robot")
    joints = [robot.joint_iq(name) for name in urdf.get_actuated_joint_names()]

    case_menu = server.gui.add_dropdown("Case", options=cases, initial_value=cases[0])
    solver_menu = server.gui.add_dropdown("Solver", options=solvers, initial_value=solvers[0])
    status = server.gui.add_markdown("")
    play = server.gui.add_checkbox("Play", initial_value=True)
    speed = server.gui.add_slider("Speed", min=.1, max=2., step=.1, initial_value=1.)
    clock = server.gui.add_slider("Time [s]", min=0., max=1., step=.01, initial_value=0.)
    server.gui.add_markdown("Orange: target · Blue: tool path · Red: obstacles")
    handles, current = [], {}

    def show():
        for handle in handles:
            handle.remove()
        handles.clear()
        case, solver = case_menu.value, solver_menu.value
        for i, (kind, kwargs) in enumerate(CASES[case].obstacles):
            translation = trimesh.transformations.translation_matrix(kwargs["center"])
            mesh = (trimesh.creation.box(extents=kwargs["size"], transform=translation) if kind == "Box" else
                    trimesh.creation.cylinder(radius=kwargs["radius"], height=kwargs["length"],
                                              transform=translation))
            handles.append(server.scene.add_mesh_simple(f"/obstacle/{i}", mesh.vertices, mesh.faces,
                                                        color=(200, 70, 70), opacity=.6))
        handles.append(server.scene.add_icosphere("/target", radius=.03, color=(240, 100, 35),
                                                  position=tuple(CASES[case].target)))
        entry = data.get((case, solver))
        current["entry"] = entry
        if entry is None:
            status.content = f"**{case}** — no saved solution for {solver}"
            return
        trajectory, r, tool = entry
        handles.append(server.scene.add_line_segments("/tool_path", np.stack((tool[:-1], tool[1:]), axis=1),
                                                      (40, 150, 220), line_width=3))
        clock.max = r.get("horizon", 3.)
        status.content = (
            f"**{case}** — {CASES[case].note}  \n"
            f"{solver}: {'solved' if r['success'] else '**failed**'} · {r['iterations']} iterations · "
            f"{r['time']:.1f} s · tool error {100*r['tool_error']:.2f} cm  \n"
            f"clearance env {100*r['env']:.1f} cm · self {100*r['self']:.1f} cm · "
            + (f"min normal force {r['fz_min']:.1f} N · base wrench residual {r['wrench']:.1e} · "
               f"cone violation {r.get('cone', float('nan')):.1f} N · " if "fz_min" in r else f"CoM margin {100*r['com']:.1f} cm · ")
            + f"foot drift {r['feet']:.1e} m"
            + (f"  \n{r['error']}" if r.get("error") else ""))

    case_menu.on_update(lambda _: show())
    solver_menu.on_update(lambda _: show())

    @server.on_client_connect
    def _(client):
        client.camera.position = (2.6, 2.0, 1.8)
        client.camera.look_at = (0.4, 0, 0.6)
        client.camera.up_direction = (0, 0, 1)

    show()
    print(f"Viser: http://{host}:{server.get_port()} (Ctrl-C to stop)", flush=True)
    last = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            entry = current.get("entry")
            if entry is not None:
                trajectory, r, _ = entry
                horizon = r.get("horizon", 3.)
                if play.value:
                    clock.value = (clock.value + speed.value*(now - last)) % (horizon + .5)
                k = int(round(min(clock.value, horizon)/horizon*(trajectory.shape[1]-1)))
                q = trajectory[:, k]
                if base_frame is not None:
                    pose = np.asarray(robot.framePose(base_frame, q)).reshape(7)
                    root.position, root.wxyz = pose[:3], pose[[6, 3, 4, 5]]
                urdf.update_cfg(q[joints])
            last = now
            time.sleep(1/30)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        workspace.cleanup()


# ------------------------------------------------------------------ suite ---
def _run_subprocess(args, case, solver):
    command = [sys.executable, "-u", __file__, "--single", case, solver, "--nodes", str(args.nodes),
               "--horizon", str(args.horizon), "--max-iterations", str(args.max_iterations), "--print-json"]
    if args.save:
        command += ["--save", str(args.save)]
    command += ["--model", args.model]
    started = time.perf_counter()
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout,
                                env={**os.environ, "OMP_NUM_THREADS": "1"})
        for line in output.stdout.splitlines()[::-1]:
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        tail = (output.stderr or output.stdout).strip().splitlines()[-3:]
        return dict(case=case, solver=solver, success=False, crashed=True, error=" | ".join(tail),
                    time=time.perf_counter()-started)
    except subprocess.TimeoutExpired:
        return dict(case=case, solver=solver, success=False, crashed=True, error="timeout",
                    time=time.perf_counter()-started)


def report(results, cases, solvers):
    table = {(r["case"], r["solver"]): r for r in results}
    width = max(len(s) for s in solvers) + 2
    print("\nsuccess / iterations / seconds (x: failed; tool error in cm when failed)")
    print(f"{'case':<13}" + "".join(f"{s:>{width+12}}" for s in solvers))
    for case in cases:
        row = f"{case:<13}"
        for solver in solvers:
            r = table.get((case, solver))
            if r is None or r.get("crashed"):
                cell = "crash" if r and r.get("error") != "timeout" else "timeout"
            else:
                mark = "ok" if r["success"] else "x"
                cell = f"{mark} {r['iterations']:>4} {r['time']:6.2f}"
                if not r["success"]:
                    cell = f"x {100*r['tool_error']:.1f}cm {r['iterations']} {r['time']:.1f}"
            row += f"{cell:>{width+12}}"
        print(row)
    print("\nper solver: solved, median time of solved [s], median iterations of solved")
    for solver in solvers:
        solved = [r for r in results if r["solver"] == solver and r.get("success")]
        times = np.median([r["time"] for r in solved]) if solved else float("nan")
        its = np.median([r["iterations"] for r in solved]) if solved else float("nan")
        print(f"  {solver:<14} {len(solved)}/{len(cases)}  {times:7.2f}  {its:6.0f}")


def main():
    global MODEL
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=list(SOLVERS))
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--horizon", type=float, default=3.)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900.)
    parser.add_argument("--json", type=Path, help="write all results here")
    parser.add_argument("--single", nargs=2, metavar=("CASE", "SOLVER"))
    parser.add_argument("--print-json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--viewer-host", default="127.0.0.1")
    parser.add_argument("--viewer-port", type=int, default=8080)
    parser.add_argument("--visualization-seconds", type=float, default=0)
    parser.add_argument("--options", type=json.loads, default={}, help="solver options (JSON) for --single")
    parser.add_argument("--model", choices=("kinematic", "dynamic"), default=MODEL,
                        help="kinematic (q, v; CoM) or dynamic (q, v, a, foot forces; unilateral forces)")
    parser.add_argument("--save", type=Path, help="save each trajectory and result to this directory")
    parser.add_argument("--view", nargs="?", const=True, metavar="DIR",
                        help="serve saved trajectories in Viser: those of this run (with --save), "
                             "or of DIR without solving")
    args = parser.parse_args()
    MODEL = args.model

    if isinstance(args.view, str):
        serve_gallery(args.view, args.viewer_host, args.viewer_port)
        return 0
    if args.view and not args.save:
        parser.error("--view without a directory needs --save")

    if args.single:
        result = run_single(*args.single, args.nodes, args.horizon, args.max_iterations,
                            visualize=args if args.visualize else False, options=args.options,
                            save=args.save)
        if args.print_json:
            print("RESULT " + json.dumps(result))
        else:
            print(json.dumps(result, indent=1))
        return 0

    from concurrent.futures import ThreadPoolExecutor
    jobs = [(case, solver) for case in args.cases for solver in args.solvers]
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for result in pool.map(lambda job: _run_subprocess(args, *job), jobs):
            status = "ok" if result.get("success") else ("crash" if result.get("crashed") else "x")
            print(f"{result['case']:<13} {result['solver']:<12} {status:<6} "
                  f"it={result.get('iterations', '-')} t={result.get('time', 0):.2f}s "
                  f"err={100*result.get('tool_error', np.nan):.2f}cm env={result.get('env', np.nan):.3f} "
                  f"self={result.get('self', np.nan):.3f} com={result.get('com', np.nan):.3f}"
                  + (f" [{result['error'][:120]}]" if result.get("error") else ""), flush=True)
            results.append(result)
    report(results, args.cases, args.solvers)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    if args.save:
        (args.save / "results.json").write_text(json.dumps(results, indent=1))
    if args.view:
        serve_gallery(args.save, args.viewer_host, args.viewer_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
