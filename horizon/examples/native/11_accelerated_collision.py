"""Replace self-collision residuals with a Kokkos batched device cost.

Collision values and derivatives are batched across shooting nodes on Kokkos's
selected execution space.
"""

import casadi as cs
import numpy as np

from horizon.examples.native.support import (
    parse_options,
    configure_logging,
    standing_configuration,
    motion_error,
)
from horizon.collision import CollisionSpheres, self_collision, self_collision_pairs
from horizon.problem import Problem
from horizon.robot import NativeRobot
from horizon.solvers import Solver, pyilqr


def run(options):
    urdf = options.urdf
    robot = NativeRobot(urdf)
    q0 = standing_configuration(robot, collision_free=False)

    # Load the full robot sphere model and its pair exclusions.
    geometry = CollisionSpheres.from_urdf(urdf)
    policy = options.policy
    n = options.nodes

    # Define the states, controls and discrete dynamics.
    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(options.dt)
    q = problem.createStateVariable("q", robot.nq)
    v = problem.createInputVariable("v", robot.nv)
    q.setBounds(robot.lower_position_limit, robot.upper_position_limit)
    v.setBounds(-np.ones(robot.nv), np.ones(robot.nv))
    problem.setInitialState(q0)
    q.setInitialGuess(q0)
    problem.setDiscreteDynamics(robot.integrate(q, problem.getDt()*v))
    frames = [f"contact_{i}" for i in range(1, 5)] + ["dagana_1_base"]
    initial = robot.framePositions(frames, q0).T

    # Fix the first four frame positions and track the fifth, the tool.
    points = robot.framePositions(frames, q)
    tool_target = initial[4] + [.4, -.2, -0.9]
    target = problem.createParameter("tool_target", 3)
    target.assign(tool_target)
    problem.createConstraint("feet", cs.vertcat(*[points[:, i]-initial[i] for i in range(4)]),
                             nodes=range(1, n+1))

    # Add the running objective and task-specific terms.
    # Make floating-base velocity 100x costlier than joint velocity, so the
    # arm does the reaching. With the feet fixed the base moves only through
    # the legs; a far target still needs it, but it tilts less.
    effort_weight = np.ones(robot.nv)
    effort_weight[:6] = 10.0
    problem.createIntermediateResidual("effort", .05*effort_weight*v/np.sqrt(2*n))
    # The tool target is a final constraint, not a weighted residual: a
    # residual heavy enough to reach the far target overpowers the collision
    # cost (it ends 3 cm in self-collision) and needs its exact Hessian.
    problem.createFinalConstraint("target", points[:, 4]-target)

    # Configure iLQR and its numerical tolerances.
    solver = Solver.make_solver(type="ilqr", prb=problem, opts={"ilqr.max_iter": options.max_iterations, "ilqr.n_threads": options.threads,
        "ilqr.enable_gn": True, "ilqr.merit_der_threshold": 1e-7, "ilqr.huu_reg": 0.0,
        "ilqr.globalization": options.globalization,
        # Weigh each node's foot constraints by its own multiplier in the
        # line-search merit: the horizon-wide maximum rejects good steps,
        # increasingly with the number of nodes.
        "ilqr.merit_weights": "node" if options.globalization == "legacy" else "global",
        "ilqr.hxx_reg_growth_factor": 10.0,
        "ilqr.constr_decomp_type": "qr", "ilqr.constraint_violation_threshold": 1e-7,
        "ilqr.defect_norm_threshold": 1e-7,
        "ilqr.enable_auglag": True,
        "ilqr.rho_base": 100.0})
    pairs = self_collision_pairs(geometry, disabled_pairs=policy)

    # This cost batches collision values and derivatives on the Kokkos backend.
    collision = robot.raw.deviceCollisionCost(spheres=geometry.native, pairs=pairs,
                                              weight=10000., margin=.01, smoothing=.001)
    solver.ilqr.setBatchedCost(list(range(n+1)), "self_collision", collision)
    print(f"Collision execution space: {collision.execution_space()}")

    # Solve; iLQR prints iteration progress by default.
    configure_logging(solver, options)
    converged = solver.solve()
    solver.print_timings()

    # Check tool tracking, foot drift and clearance. Node 0 is the given
    # initial state, which may start in collision: only the solved nodes count.
    error, drift = motion_error(robot, frames, solver.getSolutionDict()["q"], initial, tool_target)
    minimum = min(np.min(self_collision(robot, state, geometry, disabled_pairs=policy))
                  for state in solver.getSolutionDict()["q"][:, 1:].T)
    print(f"Tool error: {error:g}; foot drift: {drift:g}; self clearance: {minimum:g}")
    _, derivative_batches = collision.batch_counts()
    print(f"Collision derivative batches: {derivative_batches}")
    if options.visualize:
        from horizon.examples.native.visualization import visualize_robot
        visualize_robot(robot, urdf, solver.getSolutionDict()["q"], options.dt, options, collision_spheres=geometry, target=tool_target)
    return 0 if converged and error < .005 and drift < 1e-4 and minimum > 0 and derivative_batches > 0 else 1


def main():
    # Keep Kokkos alive until run() has destroyed the solver and its cost clones.
    # 3 s: from the standing pose the tool reaches the target within the
    # 1 rad/s joint speed limit (2.5 s is infeasible).
    options = parse_options(nodes=30, iterations=150, dt=None, horizon=3.)
    runtime = pyilqr.KokkosRuntime()
    try:
        return run(options)
    finally:
        del runtime


if __name__ == "__main__":
    raise SystemExit(main())
