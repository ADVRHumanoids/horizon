"""Track a moving tool target with real-time iteration (RTI) MPC.

Lesson 11's whole-body problem becomes a receding-horizon controller. The tool
target is a per-node parameter: every control tick assigns the reference over
the prediction horizon, runs one warm-started iLQR iteration, applies the
first control to a simulated robot and shifts the trajectory by one node.

The reference follows a predescribed circle, or with ``--interactive`` the
position of a Viser gizmo that can be dragged while the controller runs. The
gizmo may jump, so the target approaches it at ``--target-speed``: RTI tracks a
smoothly changing problem, and the preview lets it start moving early.
"""

import time

import casadi as cs
import numpy as np

from horizon.examples.native import mpc
from horizon.examples.native.support import parse_options, standing_configuration
from horizon.collision import CollisionSpheres, self_collision_pairs
from horizon.problem import Problem
from horizon.robot import NativeRobot
from horizon.solvers import Solver, pyilqr


def build(options, robot, q0, geometry):
    """Lesson 11's problem with a per-node tool target tracked by a residual."""
    n = options.nodes
    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(options.dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createInputVariable("v", robot.nv)
    q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    v.setBounds(-np.ones(robot.nv)*3, np.ones(robot.nv)*3)
    problem.enforce_bounds("auglag", weight=100.)
    problem.setInitialState(q0)
    q.setInitialGuess(q0)
    problem.setDiscreteDynamics(robot.integrate(q, problem.getDt()*v))
    frames = [f"contact_{i}" for i in range(1, 5)] + ["dagana_1_base"]
    initial = robot.framePositions(frames, q0).T

    # Fixed feet, as in lesson 11.
    points = robot.framePositions(frames, q)
    problem.constraint("feet", cs.vertcat(*[points[:, i] for i in range(4)]), nodes=range(1, n+1),
                       target=initial[:4].ravel())

    # The target is a parameter with one value per node, so the controller can
    # hand it the reference over the whole prediction horizon. Tracking is a
    # residual, not a hard constraint: a dragged target may be out of reach.
    target = problem.createParameter("tool_target", 3)
    target.assign(np.tile(initial[4][:, None], (1, n+1)))
    # Tracked over the motion and, as one more interval, at the final node.
    dt = options.dt
    problem.residual("track", points[:, 4] - target, weight=options.track_weight, over=range(1, n))
    problem.residual("track_final", points[:, 4] - target, weight=options.track_weight*np.sqrt(dt),
                     at="final")

    # Base velocity costs 100x joint velocity, so the arm does the reaching.
    effort_weight = np.ones(robot.nv)
    effort_weight[:6] = 100.0
    problem.residual("effort", effort_weight*v, weight=.05)

    # Weakly pull the joints back to the initial posture, so redundant motion
    # (base sway, elbow) unwinds once the target is reached. The floating base
    # (q[:7]) is left out: the feet constraints already hold it.
    if options.posture_weight > 0:
        problem.residual("posture", q[7:] - q0[7:], weight=options.posture_weight, over=range(1, n))
        problem.residual("posture_final", q[7:] - q0[7:], weight=options.posture_weight*np.sqrt(dt),
                         at="final")

    # Self-collision, batched on the Kokkos backend (as in lesson 11).
    collision = robot.raw.deviceCollisionCost(
        spheres=geometry.native, pairs=self_collision_pairs(geometry, disabled_pairs=options.policy),
        weight=10000., margin=.01, smoothing=.001)
    problem.device_cost("self_collision", collision, robot=robot, q=q, weight=1/(n*dt), over=range(n))
    problem.device_cost("self_collision_final", collision, robot=robot, q=q, weight=1., at="final")

    solver = Solver.make_solver(type="ilqr", prb=problem, opts={
        "ilqr.max_iter": options.max_iterations, "ilqr.n_threads": options.threads,
        "ilqr.enable_gn": True, "ilqr.merit_der_threshold": 1e-7, "ilqr.huu_reg": 0.0,
        "ilqr.hxx_reg": 10.0, "ilqr.hxx_reg_growth_factor": 10.0,
        "ilqr.merit_weights": "node",
        "ilqr.constr_decomp_type": "qr", "ilqr.constraint_violation_threshold": 1e-7,
        "ilqr.defect_norm_threshold": 1e-7,
        "ilqr.exact_residual_hessian": ["track", "track_final"],
        # Real-time iteration: each solve() is one warm-started step.
        "ilqr.rti": True})
    solver.set_iteration_callback(lambda _: True)
    return problem, solver, q, v, target, frames, initial, collision


def run(options):
    urdf = options.urdf
    robot = NativeRobot(urdf)
    q0 = np.asarray(standing_configuration(robot, collision_free=False)).ravel()
    geometry = CollisionSpheres.from_urdf(urdf)
    problem, solver, q, v, target, frames, initial, collision = build(options, robot, q0, geometry)
    n, dt = options.nodes, options.dt
    print(f"Collision execution space: {collision.execution_space()}")

    tool = lambda state: np.asarray(robot.framePositions([frames[4]], state)).ravel()
    interactive = options.interactive
    viewer = None
    if options.visualize or interactive:
        viewer = mpc.LiveViewer(robot, urdf, options, q0, initial[4] + mpc.TargetReference.CENTER)
    horizon_targets = mpc.TargetReference(initial[4], n, dt, options, viewer)

    # Converge once from the standing pose, then hand over to one iteration
    # per control tick.
    target.assign(horizon_targets(0.))
    solver.solve()
    solver.max_iter = options.iterations_per_tick or (3 if interactive else 1)

    state, t = q0.copy(), 0.
    log, timings = [], []
    duration = np.inf if interactive and not options.visualization_seconds else (
        options.visualization_seconds if interactive else options.duration)
    started = time.monotonic()
    try:
        while t < duration - 1e-9:
            solution = solver.getSolutionDict()
            qs, vs = solution["q"], solution["v"]

            # Simulated robot: integrate the first control exactly.
            state = np.asarray(robot.integrate(state, dt*vs[:, 0])).ravel()
            t += dt

            # Shift the warm start by one node and set the new initial state.
            q.setInitialGuess(np.column_stack((state, qs[:, 2:], qs[:, -1])))
            v.setInitialGuess(np.column_stack((vs[:, 1:], vs[:, -1])))
            problem.setInitialState(state)
            targets = horizon_targets(t, tool(state))
            target.assign(targets)

            tick = time.perf_counter()
            solver.solve()
            timings.append(time.perf_counter() - tick)

            feet = np.asarray(robot.framePositions(frames[:4], state)).T
            log.append((t, np.linalg.norm(tool(state) - targets[:, 0]),
                        np.abs(feet - initial[:4]).max()))
            if viewer is not None and viewer.draw_due(started, t):
                prediction = np.array([tool(x) for x in solver.getSolutionDict()["q"].T])
                viewer.update(state, targets[:, 0], prediction,
                              f"t = {t:.2f} s · tool error {100*log[-1][1]:.1f} cm · "
                              f"solve {1e3*timings[-1]:.1f} ms")
            if viewer is not None:
                viewer.pace(started, t)  # real time
    except KeyboardInterrupt:
        pass
    finally:
        if viewer is not None:
            viewer.close()

    if not log:
        return 0
    tracking, drift = mpc.report(log, timings, dt, options.settle)
    if interactive:
        return 0
    return 0 if tracking.size and tracking.max() < .03 and drift.max() < 1e-3 else 1


def main():
    options = parse_options(nodes=20, iterations=150, dt=.05, configure=mpc.add_options)
    with pyilqr.KokkosRuntime():
        try:
            return run(options)
        except RuntimeError as error:
            # run() has released the solver; Kokkos is finalized on exit.
            print(f"Solver failed: {error}")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
