"""Replace the primitive obstacle with a mesh-derived OpenVDB field."""
from pathlib import Path

import casadi as cs
import numpy as np

from horizon.collision import CollisionSpheres, environment_collision
from horizon.examples.native.support import parse_options
from horizon.problem import Problem
from horizon.robot import NativeRobot
from horizon.solvers import Solver, pyilqr


def main():
    # Set up the arm and its discrete joint-velocity dynamics.
    options = parse_options(nodes=30, iterations=50, dt=.1, arm=True)
    robot = NativeRobot(options.urdf)
    n = options.nodes
    problem = Problem(N=n, abstract_casadi_type=cs.MX)
    problem.setDt(options.dt)
    q = problem.createStateVariable("q", robot.nq)
    u = problem.createInputVariable("u", robot.nv)
    problem.setDiscreteDynamics(robot.step(q, u, options.dt))
    problem.setInitialState(np.zeros(robot.nq))
    u.setBounds(-np.ones(robot.nv), np.ones(robot.nv))
    # Speed limits as a quadratic penalty on the violation (weight 1000).
    problem.enforce_bounds("penalty", weight=1e3)

    # Seed a feasible bend around the obstacle, avoiding a symmetric collision.
    waypoint = np.array([-.15, 1.15])
    goal = np.array([.5, .5])
    guess = np.column_stack([
        2*t*waypoint if t <= .5 else waypoint + (2*t-1)*(goal-waypoint)
        for t in np.linspace(0., 1., n+1)
    ])
    q.setInitialGuess(guess)
    u.setInitialGuess(np.diff(guess, axis=1) / options.dt)

    # The obstacle lies near the midpoint of the direct joint-space route.
    tool = CollisionSpheres([("tool", [0, 0, 0], .05)])
    obstacle = pyilqr.OpenVdbDistanceField(str(options.sdf))
    clearance = environment_collision(robot, q, tool, obstacle)
    destination = robot.framePositions(["tool"], goal).reshape(3)
    target = problem.createParameter("target", 3)
    target.assign(destination)
    problem.residual("effort", u, weight=.45)
    problem.residual("tracking", robot.frame("tool").position(q) - target, weight=14, at="final")

    # Penalize low clearance at knots and at three points within each interval.
    # These are soft penalties; the denser check below is still only sampled.
    problem.inequality("collision", clearance, lower=.03, enforce="penalty", weight=140)
    between = cs.vertcat(*[
        environment_collision(robot, robot.integrate(q, options.dt*fraction*u), tool, obstacle)
        for fraction in (.25, .5, .75)
    ])
    problem.inequality("between_knots", between, lower=.03, nodes="running", enforce="penalty",
                       weight=140)

    # Solve and report the tool's progress and sampled clearance.
    solver = Solver.make_solver(type="ilqr", prb=problem,
        opts={"ilqr.max_iter": options.max_iterations, "ilqr.n_threads": options.threads,
        "ilqr.print_level": 0 if options.quiet else 1})
    solution = solver.solve()
    print(solution)
    states = solution["q"]
    final = robot.framePositions(["tool"], states[:, -1]).reshape(3)
    error = np.linalg.norm(final - destination)
    sampled = []
    defects = []
    controls = solution["u"]
    for start, end, velocity in zip(states.T[:-1], states.T[1:], controls.T):
        prediction = robot.integrate(start, options.dt*velocity)
        defects.append(np.linalg.norm(robot.difference(prediction, end)))
        delta = robot.difference(start, end)
        for fraction in np.linspace(0., 1., 11):
            sample = robot.integrate(start, fraction*delta)
            sampled.append(environment_collision(robot, sample, tool, obstacle)[0])
    minimum = min(sampled)
    start_clearance = environment_collision(robot, np.zeros(robot.nq), tool, obstacle)[0]
    goal_clearance = environment_collision(robot, goal, tool, obstacle)[0]
    direct_midpoint = environment_collision(robot, .5*goal, tool, obstacle)[0]
    print(f"Tool error: {error:g}; minimum sampled clearance: {minimum:g}; "
          f"direct-route midpoint clearance: {direct_midpoint:g}")
    defect = max(defects)
    print(f"Start clearance: {start_clearance:g}; target clearance: {goal_clearance:g}; "
          f"maximum dynamics defect: {defect:g}")

    if options.visualize:
        from horizon.examples.native.visualization import visualize_robot
        bundled = Path(__file__).resolve().parents[2] / "cpp/examples/data"
        mesh = options.mesh
        if mesh is None and options.sdf.resolve() == (bundled / "obstacle.vdb").resolve():
            mesh = bundled / "obstacle.stl"
        if mesh is None:
            print("No matching obstacle mesh to display; pass --mesh with a custom SDF.")
        visualize_robot(robot, options.urdf, states, options.dt, options,
                        target=destination, collision_spheres=tool, mesh=mesh)
    return 0 if (error < .01 and minimum > .02 and direct_midpoint < 0
                 and min(start_clearance, goal_clearance) > .2 and defect < 1e-5) else 1


if __name__ == "__main__":
    raise SystemExit(main())
