"""Whole-body inverse kinematics as a single-node iLQR problem (Kyon, fixed feet).

The reaching benchmark's scenes (fixed feet, joint limits, self-collision,
environment clearance, CoM inside the support polygon) posed as one node: the
state q is the *free initial state* of an N = 1 problem with no dynamics
(q+ = q), so iLQR's initial-state optimization is the whole solver. Each
iteration linearizes the feet constraints, builds the Gauss-Newton model of the
residuals and solves the resulting equality-constrained QP over dq.

  offline   one IK solve to convergence, from the standing pose; with
            --restarts K, up to K more solves from random arm configurations
            when that one is not feasible (a local optimum against an
            obstacle: pillar, under_bar)
  online    closed-loop IK: a target moves towards the case's target at bounded
            speed and every control tick runs ONE warm-started iteration
            (real-time iteration), keeping the configuration close to the
            previous one. The solution of one tick is the start of the next.

  python single_node_ik.py offline --case pillar
  python single_node_ik.py online --case shelf_slot --duration 6
  python single_node_ik.py offline --case pillar --formulation hard --restarts 10 \
      --opts '{"ilqr.initial_state_qp": "daqp"}'
  python single_node_ik.py offline --all          # every case, summary table

control "velocity" (online only) is the classic velocity IK instead: the
current configuration is the *fixed* initial state, the input is the joint
velocity v and q1 = q0 (+) v dt; every task term is on node 1. With a QP
backend the velocity limits (input bounds of node 0) and the node-1
inequalities are hard rows of the QP over v (iLQR's first-input QP).

  python single_node_ik.py online --case side --control velocity --formulation hard \
      --velocity-limit 1 --opts '{"ilqr.initial_state_qp": "daqp"}'
"""
import argparse
import gc
import json
import time

import casadi as cs
import numpy as np

from horizon.examples.native.reaching_benchmark import ILQR_BASE, _collision_terms
from horizon.examples.native.reaching_scene import (
    CASES, COM_MARGIN, FEET, POSTURE_WEIGHT, REACHED_ANGLE, ROTATION_SCALE, TOOL, URDF, make_scene, pose_metrics,
    start_configuration, target_vector, tool_errors, tool_residual)

TARGET_WEIGHT = 100.   # reach residual, as the benchmark's final tool error
VELOCITY_LIMIT = 1.    # joint velocity limit of control "velocity" [rad/s]
DAMPING_WEIGHT = .05   # distance to the previous configuration (velocity cost)
ARM_JOINTS = ("shoulder", "elbow", "wrist")  # randomized by restarts


class SingleNodeIK:
    """One IK problem: its parameters are the target and the previous configuration.

    formulation "soft": collisions are Kokkos batched hinge costs, the CoM margin a
    hinge residual, joint limits a quadratic penalty (or hard rows of the initial-state
    QP when options select a backend). "hard": collision clearances (smooth minimum per
    link pair for the self pairs, one per sphere for the environment) and the CoM margin
    are inequality constraints of the initial-state QP, which needs a backend.

    control "position": q is the free initial state (above), with the exact
    Hessian of the target residual (options may set
    "ilqr.exact_residual_hessian" to False for Gauss-Newton). "velocity": q0 is
    fixed to the current configuration, the input is the velocity v (bounded
    by velocity_limit on the joints), q1 = q0 (+) v dt and the terms are on
    node 1; "hard" also makes the joint limits node-1 inequalities. The QP is
    then over v (iLQR's first-input QP).

    pose: a 6D target (position and the case's orientation): the target
    parameter has 7 entries (position, quaternion x y z w) and the residual is
    the frame pose error (orientation scaled by ROTATION_SCALE m/rad)."""

    def __init__(self, case, *, iterations=30, options=None, damping=DAMPING_WEIGHT,
                 posture=POSTURE_WEIGHT, formulation="soft", control="position", dt=.01,
                 velocity_limit=VELOCITY_LIMIT, pose=False, smoothing=0., error_damping=0.):
        if formulation == "hard" and (options or {}).get("ilqr.initial_state_qp", "none") == "none":
            raise ValueError("formulation 'hard' needs ilqr.initial_state_qp")
        from horizon.problem import Problem
        from horizon.robot import NativeRobot
        from horizon.solvers import Solver

        if control not in ("position", "velocity"):
            raise ValueError(f"unknown control '{control}'")
        self.case = case
        self.control = control
        self.robot = robot = NativeRobot(URDF)
        q0 = start_configuration(robot, case.start)
        self.scene = scene = make_scene(robot, case, q0)
        # node of the configuration the terms act on, and the solution's
        node = self.node = 0 if control == "position" else 1

        problem = self.problem = Problem(N=1, abstract_casadi_type=cs.MX)
        q = self.q = problem.createStateVariable("q", robot.nq)
        q.setInitialGuess(q0)
        lower, upper = robot.lower_position_limit, robot.upper_position_limit
        if control == "position":
            problem.setDt(1.)
            u = problem.createInputVariable("u", 1)  # unused: node 0 is the whole problem
            q.setBounds(lower, upper)
            problem.setDiscreteDynamics(q)
        else:
            self.dt = dt
            problem.setDt(dt)
            self.v = u = problem.createInputVariable("v", robot.nv)
            u.setInitialGuess(np.zeros(robot.nv))
            self.set_velocity_limit(velocity_limit)
            problem.setDiscreteDynamics(robot.integrate(q, dt*u))
            q.setBounds(q0, q0, nodes=0)  # the current configuration, see solve()
            joints = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper))
            if formulation == "hard":
                limits = problem.createConstraint("joint_limits", q[joints.tolist()], nodes=[1])
                limits.setBounds(lower[joints], upper[joints])
            else:
                q.setBounds(lower, upper, nodes=1)

        points = robot.framePositions(FEET + [TOOL], q)
        feet0 = scene["feet0"]
        problem.createConstraint("feet", cs.vertcat(*[points[:, i]-feet0[i] for i in range(4)]), nodes=[node])

        self.pose = pose
        self.target = problem.createParameter("target", 7 if pose else 3)
        self.previous = problem.createParameter("q_previous", robot.nq)
        self.target.assign(target_vector(case, pose))
        self.previous.assign(q0)
        error = tool_residual(robot, q, self.target, pose) if pose else points[:, 4] - self.target
        problem.createResidual("target", TARGET_WEIGHT*error, nodes=[node])
        # Redundancy: stay near the previous configuration (a velocity cost,
        # the floating base penalized harder) and near the start posture.
        effort = np.ones(robot.nv)
        effort[:6] = 10.
        if control == "position":
            problem.createResidual("damping", damping*effort*robot.difference(self.previous, q), nodes=[0])
            problem.createIntermediateResidual("u", 1e-3*u)
        else:
            # the same cost: q1 - q0 = v dt, and q0 is the previous configuration.
            # error_damping c: the weight is sqrt(damping^2 + c |e|^2), e the tool
            # error at q0 (set by solve()): heavy only far from the target.
            self.damping, self.error_damping = damping, error_damping
            self.damping_weight = problem.createParameter("damping_weight", 1)
            self.damping_weight.assign([damping])
            problem.createIntermediateResidual("damping", self.damping_weight*effort*dt*u)
            # smoothing: the change of velocity from the previous tick
            self.smoothing = smoothing
            self.v_previous = problem.createParameter("v_previous", robot.nv)
            self.v_previous.assign(np.zeros(robot.nv))
            if smoothing > 0:
                problem.createIntermediateResidual("smoothing", smoothing*dt*(u - self.v_previous))
        weights = np.full(robot.nv, posture)
        weights[:6] = 0.
        problem.createResidual("posture", weights*robot.difference(q0, q), nodes=[node])

        A, b = scene["support"]
        stability = b - A @ robot.comPosition(q)[:2]
        if formulation == "hard":
            constraint = problem.createConstraint("stability", stability, nodes=[node])
            constraint.setBounds(np.full(4, COM_MARGIN), np.full(4, np.inf))
        else:
            problem.createResidual("stability", 100*cs.fmax(COM_MARGIN - stability, 0), nodes=[node])

        # Collisions: batched hinge costs (soft) or inequality constraints (hard), on one node.
        self.batched = _collision_terms(problem, robot, q, "ilqr", formulation, scene["full"], scene["upper"],
                                        scene["pairs"], scene["sdf"], 1, nodes=[node])

        opts = {**ILQR_BASE, "ilqr.max_iter": iterations, "ilqr.n_threads": 1, "ilqr.huu_reg": 1e-6}
        if control == "position":
            # Exact Hessian of the target residual: Gauss-Newton misses its
            # curvature, large at an unreachable target (straight arm), where
            # one iteration per tick then zigzags across the reach boundary.
            opts["ilqr.exact_residual_hessian"] = "target"
        opts.update(options or {})
        self.solver = solver = Solver.make_solver(type="ilqr", prb=problem, opts=opts)
        solver.set_iteration_callback(lambda _: True)
        for name, cost in self.batched.items():
            solver.ilqr.setBatchedCost([node], name, cost)

    def set_velocity_limit(self, limit):
        """control "velocity": |v| <= limit on the joints (the base is free: the
        feet constraints move it); takes effect at the next solve."""
        bound = np.full(self.robot.nv, np.inf)
        bound[6:] = limit
        self.v.setBounds(-bound, bound)

    def random_seed(self, rng, shrink=.1, draws=100):
        """The start pose with every arm joint drawn uniformly within its limits
        (shrunk by `shrink` of the range on each side); legs and base unchanged,
        so the feet stay where they are. Draws until the arms are free of
        self-collision: from interpenetrating arms the linearized clearances
        often admit no step, and every QP of the attempt is infeasible."""
        raw = self.robot.raw
        arm = [raw.joint_iq(name) for name in raw.joint_names if name.startswith(ARM_JOINTS)]
        lower = self.robot.lower_position_limit[arm]
        upper = self.robot.upper_position_limit[arm]
        margin = shrink*(upper - lower)
        for _ in range(draws):
            q = self.scene["q0"].copy()
            q[arm] = rng.uniform(lower + margin, upper - margin)
            if pose_metrics(self.robot, self.scene, q[:, None])["self"] > 0:
                break
        return q

    def solve_with_restarts(self, q_start, target, restarts, rng, *, previous=None, max_iterations=None,
                            first=None, record=False):
        """Solve from q_start; until a feasible result reaches the target, solve
        again from a random arm configuration (random_seed), up to `restarts`
        times. Keeps the best result: feasible first, then closest to the
        target (an unreachable target spends every restart on the best
        least-squares reach). Every attempt solves the same problem (damping
        towards `previous`, default q_start): only the initial guess changes.
        `first` is an already computed (q, info) from q_start. record: the
        result's "history" lists every attempt as a dict (iterates, result).

        Returns (q, result of q, totals over the attempts, attempts)."""
        target = np.asarray(target, float)
        previous = q_start if previous is None else previous
        q, info = first if first is not None else self.solve(q_start, target, previous=previous,
                                                             max_iterations=max_iterations, record=record)
        history = []

        def evaluate(q, info):
            result = dict(**{k: v for k, v in info.items() if k != "iterates"}, **self.report(q, target))
            result["success"] = feasible(self.case, result)
            if record:
                history.append(dict(iterates=info.get("iterates", [q]), result=result))
            return result
        best_q, best = q, evaluate(q, info)
        totals = {k: info[k] for k in ("time", "iterations", "qp_calls", "qp_failures", "qp_iterations", "qp_time")}
        rank = lambda r: (not r["success"], r["tool_error"] + ROTATION_SCALE*(r.get("orientation_error") or 0.))
        attempts = 1
        while not (best["success"] and reached(best)) and attempts <= restarts:
            q, info = self.solve(self.random_seed(rng), target, previous=previous, max_iterations=max_iterations,
                                 record=record)
            attempts += 1
            for k in totals:
                totals[k] += info[k]
            candidate = evaluate(q, info)
            if rank(candidate) < rank(best):
                best_q, best = q, candidate
        if record:
            best = dict(best, history=history)
        return best_q, best, totals, attempts

    def tool(self, q):
        return np.asarray(self.robot.framePositions([TOOL], q)).ravel()

    def solve(self, q_start, target, *, previous=None, max_iterations=None, record=False):
        """Solve from q_start; the damping is towards `previous` (default q_start).
        record: info["iterates"] lists the configuration after every accepted
        iteration, from q_start."""
        self.q.setInitialGuess(q_start)
        if self.control == "velocity":
            # one step from the current configuration: q0 = q_start, fixed
            self.q.setBounds(q_start, q_start, nodes=0)
            self.v.setInitialGuess(np.zeros(self.robot.nv))
            if self.error_damping > 0:
                tool = np.asarray(self.tool(q_start)).ravel()[:3]
                error = np.linalg.norm(tool - np.asarray(target, float)[:3])
                self.damping_weight.assign([np.sqrt(self.damping**2 + self.error_damping*error**2)])
        self.previous.assign(q_start if previous is None else previous)
        self.target.assign(np.asarray(target, float))
        if max_iterations is not None:
            self.solver.max_iter = max_iterations
        started = time.perf_counter()
        error = None
        try:
            converged = bool(self.solver.solve())
        except Exception as exception:  # keep the last iterate
            converged, error = False, f"{type(exception).__name__}: {exception}"
        elapsed = time.perf_counter() - started
        q = np.asarray(self.solver.ilqr.getStateTrajectory())[:, self.node].copy()
        if self.control == "velocity":
            self.v_previous.assign(np.asarray(self.solver.ilqr.getInputTrajectory())[:, 0].copy())
        qp = self.solver.ilqr.getInitialStateQpInfo()
        extra = {}
        if record:
            extra["iterates"] = [np.asarray(q_start, float).copy()] + [
                np.asarray(h.xtrj)[:, self.node].copy() for h in self.solver.ilqr.getIterationHistory() if h.accepted]
        return q, dict(converged=converged, error=error, time=elapsed, **extra,
                       iterations=len(self.solver.ilqr.getIterationHistory()),
                       qp_calls=qp["calls"], qp_failures=qp["failures"],
                       qp_iterations=qp["iterations"], qp_time=qp["seconds"], qp_rows=qp["rows"])

    def report(self, q, target):
        """Feasibility metrics, tool_error [m] and, for a 7-entry (pose)
        target, orientation_error [rad]."""
        result = pose_metrics(self.robot, self.scene, q)
        result["tool_error"], orientation = tool_errors(self.robot, q, target)
        if orientation is not None:
            result["orientation_error"] = orientation
        return result


REACHED = .01  # tool error of a reached target [m]


def slerp(a, b, s):
    """Spherical interpolation of unit quaternions (x, y, z, w), shortest arc."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 1 - 1e-9:
        q = a + s*(b - a)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1-s)*theta)*a + np.sin(s*theta)*b)/np.sin(theta)
    return q/np.linalg.norm(q)


def reached(r):
    """Position within REACHED and, for a pose target, orientation within REACHED_ANGLE."""
    return r["tool_error"] < REACHED and (r.get("orientation_error") is None or r["orientation_error"] < REACHED_ANGLE)


def feasible(case, r, tolerance=2e-3):
    return bool(r["env"] > -tolerance and r["self"] > -tolerance and r["com"] > -tolerance
                and r["feet"] < 1e-3 and r["limits"] < 5e-3 and (reached(r) or not case.reachable))


# ---------------------------------------------------------------- offline ---
def offline(case_name, options, iterations=30, visualize=False, formulation="soft", repeat=1,
            restarts=0, seed=0, case=None, pose=False):
    """One solve from the start pose; with repeat > 1 the fastest of identical
    solves is reported (the first one also pays for first-call allocations).
    restarts > 0: SingleNodeIK.solve_with_restarts; times and iteration counts
    then add up over the attempts. case: the Case (default CASES[case_name]).
    pose: a 6D target (the case's orientation too)."""
    case = CASES[case_name] if case is None else case
    ik = SingleNodeIK(case, iterations=iterations, options=options, formulation=formulation, pose=pose)
    q0 = ik.scene["q0"]
    target = target_vector(case, pose)
    q, info = ik.solve(q0, target)
    for _ in range(repeat - 1):
        _, again = ik.solve(q0, target)
        if again["time"] < info["time"]:
            info.update(time=again["time"], qp_time=again["qp_time"])
    q, best, totals, attempts = ik.solve_with_restarts(q0, target, restarts, np.random.default_rng(seed),
                                                       first=(q, info))
    result = dict(case=case_name, template=case.template or case_name, **best)
    if restarts:
        # The winning attempt's own figures, then the totals over all attempts.
        result.update(attempts=attempts, last_iterations=best["iterations"], last_time=best["time"], **totals)
    if visualize:
        from horizon.examples.native.reaching_benchmark import _visualize
        _visualize(ik.robot, case, ik.scene, np.column_stack((q0, q)), 1., options=visualize)
    return result


# ----------------------------------------------------------------- online ---
def online(case_name, options, duration=6., dt=.02, speed=.3, iterations_per_tick=1, damping=.3,
           visualize=False, formulation="soft", control="position", velocity_limit=VELOCITY_LIMIT, case=None,
           pose=False, smoothing=0., error_damping=0.):
    """Closed-loop IK. The target leaves the tool at `speed` [m/s] along the
    straight line to the case's target; the controller never plans around an
    obstacle on that line, only reacts to it. control "velocity": each tick is
    one velocity-IK step of length dt (see SingleNodeIK)."""
    case = CASES[case_name] if case is None else case
    ik = SingleNodeIK(case, iterations=iterations_per_tick, options=options, damping=damping,
                      formulation=formulation, control=control, dt=dt, velocity_limit=velocity_limit, pose=pose,
                      smoothing=smoothing, error_damping=error_damping)
    q = ik.scene["q0"].copy()
    goal = target_vector(case, pose)
    start = np.asarray(ik.robot.framePose(TOOL, q)).ravel()[:goal.size]  # position (and orientation)
    length = max(np.linalg.norm(goal[:3] - start[:3]), 1e-9)
    # Converge once on the start (the first tick is not real time), then tick.
    ik.solve(q, start, max_iterations=30)
    log, history = [], [q]
    qp = dict(qp_calls=0, qp_failures=0, qp_iterations=0, qp_time=0.)
    for tick in range(int(duration/dt)):
        t = (tick+1)*dt
        # position along the line at `speed`, orientation by slerp at the same rate
        s = min(1., speed*t/length)
        target = start + (goal - start)*s
        if pose:
            target[3:] = slerp(start[3:], goal[3:], s)
        previous = q
        q, info = ik.solve(q, target, max_iterations=iterations_per_tick)
        for key in qp:
            qp[key] += info[key]
        metrics = ik.report(q, target)
        # largest joint velocity of the tick
        velocity = np.abs(np.asarray(ik.robot.difference(previous, q)).ravel()[6:]).max()/dt
        log.append(dict(t=t, time=info["time"], error=metrics["tool_error"], velocity=velocity,
                        angle=metrics.get("orientation_error", 0.),
                        **{k: metrics[k] for k in ("env", "self", "com", "feet", "limits")}))
        history.append(q)
    final = ik.report(q, goal)
    times = np.array([row["time"] for row in log])
    result = dict(case=case_name, template=case.template or case_name, ticks=len(log), median_ms=1e3*float(np.median(times)),
                  max_ms=1e3*float(times.max()),
                  tracking=float(np.max([row["error"] for row in log])),
                  final_error=final["tool_error"], env=min(r["env"] for r in log),
                  self=min(r["self"] for r in log), com=min(r["com"] for r in log),
                  feet=max(r["feet"] for r in log), limits=max(r["limits"] for r in log),
                  velocity=max(r["velocity"] for r in log), **qp)
    final_errors = dict(tool_error=final["tool_error"])
    if pose:
        result.update(final_orientation_error=final["orientation_error"],
                      angle_tracking=float(max(r["angle"] for r in log)))
        final_errors["orientation_error"] = final["orientation_error"]
    result["success"] = bool(feasible(case, dict(result, **final_errors), 5e-3)
                             and result["tracking"] < .05)
    if visualize:
        from horizon.examples.native.visualization import visualize_robot
        visualize_robot(ik.robot, URDF, np.column_stack(history), dt, visualize, target=goal[:3])
    return result


def run(mode, case_name, args):
    try:
        extra = json.loads(args.opts)
        if mode == "offline" and args.control == "velocity":
            raise ValueError("control 'velocity' is online only")
        if mode == "offline":
            return offline(case_name, extra, args.iterations, args.visualize and args, args.formulation,
                           args.repeat, args.restarts, args.seed, case=args.cases[case_name], pose=args.pose)
        return online(case_name, extra, args.duration, args.dt, args.speed, args.ticks, args.damping,
                      args.visualize and args, args.formulation, args.control, args.velocity_limit,
                      case=args.cases[case_name], pose=args.pose)
    except Exception as exception:
        return dict(case=case_name, success=False, error=f"{type(exception).__name__}: {exception}")
    finally:
        gc.collect()  # release this case's batched costs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("offline", "online"))
    parser.add_argument("--case", default="free_near", help="a case name (curated, or of --dataset)")
    parser.add_argument("--pose", action="store_true",
                        help="6D target: position and the case's orientation (cases of a --dataset)")
    parser.add_argument("--dataset", help="cases of a generated dataset (reaching_dataset.py) instead of the "
                                          "curated ones")
    parser.add_argument("--all", action="store_true", help="run every case")
    parser.add_argument("--iterations", type=int, default=30, help="offline iteration limit")
    parser.add_argument("--duration", type=float, default=6., help="online: simulated seconds")
    parser.add_argument("--dt", type=float, default=.02, help="online: control period [s]")
    parser.add_argument("--speed", type=float, default=.3, help="online: target speed [m/s]")
    parser.add_argument("--ticks", type=int, default=1, help="online: iLQR iterations per tick")
    parser.add_argument("--damping", type=float, default=.3, help="online: weight of the step to the previous q")
    parser.add_argument("--control", choices=("position", "velocity"), default="position",
                        help="online: position (free q, no dynamics) or velocity (fixed q0, input v, q1 = q0 + v dt)")
    parser.add_argument("--velocity-limit", type=float, default=VELOCITY_LIMIT,
                        help="control velocity: joint velocity limit [rad/s]")
    parser.add_argument("--formulation", choices=("soft", "hard"), default="soft",
                        help="hard: clearances and CoM as QP inequalities (needs ilqr.initial_state_qp)")
    parser.add_argument("--opts", default="{}", help="extra iLQR options (JSON)")
    parser.add_argument("--repeat", type=int, default=1, help="offline: report the fastest of this many solves")
    parser.add_argument("--restarts", type=int, default=0,
                        help="offline: up to this many solves from random arm configurations if infeasible")
    parser.add_argument("--seed", type=int, default=0, help="offline: random seed of the restarts")
    parser.add_argument("--json", help="write the results to this file")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--viewer-host", default="127.0.0.1")
    parser.add_argument("--viewer-port", type=int, default=8080)
    parser.add_argument("--visualization-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.dataset:
        from horizon.examples.native.reaching_dataset import load_cases
        args.cases = load_cases(args.dataset)
    else:
        args.cases = CASES
    if not args.all and args.case not in args.cases:
        parser.error(f"unknown case {args.case!r}")

    from horizon.solvers import pyilqr
    runtime = pyilqr.KokkosRuntime()  # the batched costs must not outlive it
    try:
        results = [run(args.mode, name, args) for name in (args.cases if args.all else [args.case])]
    finally:
        del runtime
    if args.json:
        with open(args.json, "w") as stream:
            json.dump(results, stream, indent=1)
    for r in results:
        if "error" in r and not r.get("success") and "env" not in r:
            print(f"{r['case']:<14} CRASH {r['error']}")
        elif args.mode == "offline":
            attempts = f" attempts={r['attempts']}" if "attempts" in r else ""
            print(f"{r['case']:<14} {'ok ' if r['success'] else 'FAIL'} it={r['iterations']:<3} "
                  f"t={1e3*r['time']:6.1f}ms err={100*r['tool_error']:.2f}cm"
                  + (f" rot={np.degrees(r['orientation_error']):.2f}deg" if "orientation_error" in r else "")
                  + f" env={r['env']:.3f} "
                  f"self={r['self']:.3f} com={r['com']:.3f} feet={r['feet']:.1e} lim={r['limits']:.1e}{attempts}")
        else:
            print(f"{r['case']:<14} {'ok ' if r['success'] else 'FAIL'} tick median={r['median_ms']:.2f}ms "
                  f"max={r['max_ms']:.2f}ms track={100*r['tracking']:.1f}cm final={100*r['final_error']:.2f}cm "
                  f"env={r['env']:.3f} self={r['self']:.3f} com={r['com']:.3f} feet={r['feet']:.1e} "
                  f"vmax={r['velocity']:.2f}rad/s qp_fail={r['qp_failures']}")
    return 0 if all(r.get("success") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
