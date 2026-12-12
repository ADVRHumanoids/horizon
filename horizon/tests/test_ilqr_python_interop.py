"""Legacy Horizon and native-manager regressions against the compiled extension."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import casadi as cs
import numpy as np

# CTest selects its own freshly built module instead of a stale package copy.
if os.environ.get("HORIZON_PYILQR_EXTENSION"):
    spec = importlib.util.spec_from_file_location("horizon.solvers.pyilqr", os.environ["HORIZON_PYILQR_EXTENSION"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module

from horizon.problem import Problem
from horizon.solvers import Solver, pyilqr
from horizon.solvers.function_manager import SymbolicFunctionManager

URDF = Path(os.environ.get("KYON_URDF") or str(Path(__file__).resolve().parents[1] /
            "cpp/tests/data/kyon_full_spheres.urdf"))


def reference_qp(N, dt, initial, goal_node, goal, weights, active):
    """Independent equality-constrained dense QP for the legacy DSL test."""
    diagonal = np.zeros(2*N+1)
    for k in range(N):
        diagonal[k] = .04/N if k in active else 0
        diagonal[N+1+k] = (1 + (weights[k]**2 if k in active else 0))/N
    diagonal[N] = .09
    A = np.zeros((N+2, 2*N+1)); b = np.zeros(N+2)
    A[0, 0] = 1; b[0] = initial
    for k in range(N):
        A[k+1, k] = -1; A[k+1, k+1] = 1; A[k+1, N+1+k] = -dt
    A[-1, goal_node] = 1; b[-1] = goal
    K = np.block([[2*np.diag(diagonal), A.T], [A, np.zeros((N+2, N+2))]])
    return np.linalg.solve(K, np.r_[np.zeros(2*N+1), b])[:2*N+1]


class HorizonPythonInterop(unittest.TestCase):
    def test_state_regularization_is_settable_at_run_time(self):
        problem = Problem(2)
        x = problem.createStateVariable("x", 1)
        u = problem.createInputVariable("u", 1)
        problem.setDynamics(u)
        problem.setDt(1.)
        problem.setInitialState([0.])
        problem.createIntermediateCost("effort", u*u)
        problem.createFinalCost("target", (x-1)**2)
        solver = Solver.make_solver("ilqr", problem, {"ilqr.hxx_reg": 0.})
        self.assertEqual(solver.ilqr.getStateRegularization(), 0.)
        solver.ilqr.setStateRegularization(5.)
        self.assertEqual(solver.ilqr.getStateRegularization(), 5.)
        solver.set_iteration_callback(lambda _: True)
        solver.solve()
        self.assertGreaterEqual(solver.ilqr.getStateRegularization(), 5.)  # the floor holds
        with self.assertRaises(ValueError):
            solver.ilqr.setStateRegularization(-1.)

    def test_augmented_state_and_control_bounds(self):
        for control_upper, expected in ((.25, .25), (.8, .4)):
            with self.subTest(control_upper=control_upper):
                problem = Problem(1)
                x = problem.createStateVariable("x", 1)
                u = problem.createInputVariable("u", 1)
                problem.setDynamics(u)
                problem.setDt(1.)
                problem.setInitialState([0.])
                x.setBounds(-np.inf, .4, nodes=[1])
                u.setBounds(-.5, control_upper)
                problem.createIntermediateCost("effort", .01*u*u)
                problem.createFinalCost("target", (x-2)**2)
                solver = Solver.make_solver("ilqr", problem, {
                    "ilqr.enable_auglag": True, "ilqr.max_iter": 150,
                    "ilqr.constraint_violation_threshold": 1e-8,
                    "ilqr.merit_der_threshold": 1e-12})
                solver.set_iteration_callback(lambda r: True)
                self.assertTrue(solver.solve())
                np.testing.assert_allclose(solver.u_opt, [[expected]], atol=1e-7)
                np.testing.assert_allclose(solver.x_opt, [[0., expected]], atol=1e-7)

    def test_legacy_parameters_nodes_warm_start_and_exports(self):
        for abstract in (cs.SX, cs.MX):
            for gn, threads in ((False, 0), (True, 2)):
                with self.subTest(abstract=abstract.__name__, gn=gn, threads=threads):
                    N = 8; dt = .25
                    problem = Problem(N, abstract_casadi_type=abstract, receding=True)
                    x = problem.createStateVariable("x", 1)
                    u = problem.createInputVariable("u", 1)
                    w = problem.createParameter("weight", 1)
                    goal = problem.createParameter("goal", 1)
                    weights = np.linspace(.8, 1.2, N+1)
                    w.assign(weights[None, :]); goal.assign(.6)
                    problem.setDynamics(u); problem.setDt(dt); problem.setInitialState([0])
                    u.setBounds(-3, 3)
                    problem.createIntermediateResidual("effort", u)
                    tracking = problem.createIntermediateResidual("tracking", cs.vertcat(.2*x, w*u))
                    problem.createFinalResidual("terminal", .3*x)
                    endpoint = problem.createFinalConstraint("endpoint", x-goal)
                    solver = Solver.make_solver("ilqr", problem, {"ilqr.enable_gn": gn,
                        "ilqr.legacy_problem_cost_scaling": True,
                        "ilqr.n_threads": threads, "ilqr.max_iter": 30, "ilqr.merit_der_threshold": 1e-10})
                    events = []
                    solver.set_iteration_callback(lambda r: events.append((r.iter, r.cost, r.accepted)) or True)
                    for initial, value, node, active in ((0., .6, N, list(range(N))),
                                                         (.1, -.5, N-2, list(range(0, N, 2)))):
                        problem.setInitialState([initial]); goal.assign(value)
                        tracking.setNodes(active); endpoint.setNodes([node])
                        self.assertTrue(solver.solve())
                        expected = reference_qp(N, dt, initial, node, value, weights, active)
                        np.testing.assert_allclose(solver.x_opt.ravel(), expected[:N+1], atol=2e-6)
                        np.testing.assert_allclose(solver.u_opt.ravel(), expected[N+1:], atol=2e-6)
                        np.testing.assert_allclose(solver.getDt(), dt)
                        np.testing.assert_array_equal(solver.getSolutionDict()["x"], solver.x_opt)
                        self.assertLess(abs(solver.getConstraintsValues()["endpoint"][0, node]), 1e-7)
                        self.assertTrue(solver.getCostsValues())
                        x.setInitialGuess(solver.x_opt); u.setInitialGuess(solver.u_opt)
                    self.assertTrue(events)
                    self.assertTrue(solver.ilqr.getIterationHistory())
                    solver.print_timings()  # Also valid in non-profiling builds.
                    saved = solver.save()
                    restored = cs.Function.deserialize(saved["dynamics"])
                    self.assertAlmostEqual(float(restored(.2, .1, dt)[0]), .225)

    def test_resolve_picks_up_constraint_targets_and_skips_unchanged_structure(self):
        N = 6
        problem = Problem(N, abstract_casadi_type=cs.MX)
        x = problem.createStateVariable("x", 1)
        u = problem.createInputVariable("u", 1)
        problem.setDynamics(u); problem.setDt(.2); problem.setInitialState([0])
        problem.createIntermediateResidual("effort", u)
        endpoint = problem.createFinalConstraint("endpoint", x)
        solver = Solver.make_solver("ilqr", problem, {"ilqr.max_iter": 30})
        solver.set_iteration_callback(lambda _: True)
        refreshes = []
        update = solver._update_nodes
        solver._update_nodes = lambda: refreshes.append(1) or update()
        iterations_timed, histories = [], []
        for goal in (.5, .5, -.3):
            endpoint.setBounds(goal, goal)
            self.assertTrue(solver.solve())
            self.assertAlmostEqual(float(solver.x_opt[0, -1]), goal, places=6)
            iterations_timed.append(len(solver.ilqr.getProfilingInfo().timings.get("solve", [])))
            histories.append(len(solver.ilqr.getIterationHistory()))
        # Profiling and iteration history cover the last solve only ("solve"
        # is timed per iteration; empty without profiling): receding-horizon
        # loops must not accumulate them, so the warm-started repeat records
        # no more than the first.
        self.assertLessEqual(iterations_timed[1], iterations_timed[0])
        self.assertTrue(0 < histories[1] <= histories[0])
        # The repeated goal reuses the solver structures; a new one rebuilds them.
        self.assertEqual(len(refreshes), 2)

    def test_native_graph_parameters_nested_calls_and_lifetime(self):
        x = cs.MX.sym("x"); u = cs.MX.sym("u"); p = cs.MX.sym("p")
        z = cs.SX.sym("z")
        square = pyilqr.CasadiFunction(cs.Function("square", [z], [z*z]))
        functions = SymbolicFunctionManager()
        call = functions.addNative("square", square)
        functions.addExpression("dynamics", [x, u, p], x+u+p, False)
        functions.addResidual("res", [x, u], cs.vertcat(call(call(x)) - .2, u))
        solver = pyilqr.IterativeLQR(functions, "dynamics", 4, {"ilqr.n_threads": 2})
        solver.setResidual(list(range(5)), functions, "res")
        solver.setParameterValue("p", np.full((1, 5), .05))
        lb = np.full((1, 5), -np.inf); ub = -lb; lb[0, 0] = ub[0, 0] = 1
        solver.setStateBounds(lb, ub)
        del call, square, functions
        self.assertTrue(solver.solve(80))
        # Intentional Euclidean/native ambient operations are quiet. The
        # programmatic summary remains available in non-profiling builds.
        self.assertEqual(solver.getCompatibilitySummary(), [])
        states = solver.getStateTrajectory()
        np.testing.assert_allclose(np.diff(states), solver.getInputTrajectory()+.05, atol=1e-7)

    @unittest.skipUnless(URDF.is_file() and hasattr(pyilqr, "PinocchioModel"),
                         "Requires a Pinocchio-enabled extension and the Kyon URDF")
    def test_native_kyon_fk_derivatives_and_horizon_solve(self):
        import pinocchio as pin
        from horizon.examples.ilqr_native_pinocchio import make_problem
        model = pin.buildModelFromUrdf(str(URDF)); data = model.createData()
        for threads in (0, 2):
            solver, robot, positions = make_problem(URDF, 12, threads)
            q0 = solver.prb.getState().getInitialGuess()[:, 0]
            value, J = positions.valueAndJacobian(q0)
            pin.computeJointJacobians(model, data, q0); pin.updateFramePlacements(model, data)
            frame_ids = [model.getFrameId(f"contact_{i}") for i in range(1, 5)] + [model.getFrameId("dagana_1_base")]
            expected = np.array([data.oMf[f].translation.copy() for f in frame_ids])
            np.testing.assert_allclose(value.reshape(3, 5).T, expected, atol=1e-12)
            direction = np.linspace(-.03, .03, model.nv); eps = 1e-6
            plus = pin.integrate(model, q0, eps*direction); minus = pin.integrate(model, q0, -eps*direction)
            numerical = (positions.evaluate(plus)-positions.evaluate(minus))/(2*eps)
            np.testing.assert_allclose(J@((plus-minus)/(2*eps)), numerical, atol=1e-8)
            # A numerical solve must not enter Python Pinocchio's FK function.
            with patch.object(pin, "forwardKinematics", side_effect=AssertionError("Python FK called")):
                self.assertTrue(solver.solve())
                solver.prb.getState().setInitialGuess(solver.x_opt)
                solver.prb.getInput().setInitialGuess(solver.u_opt)
                parameter = solver.prb.getParameters("tool_target")
                parameter.assign(parameter.getValues()[:, -1] + [0, .005, 0])
                self.assertTrue(solver.solve())
            trajectory = solver.getSolutionDict()["q"]
            points = np.array([positions.evaluate(q).reshape(3, 5).T for q in trajectory.T])
            self.assertLess(np.linalg.norm(points[:, :4]-points[0, :4], axis=-1).max(), 1e-4)
            target = solver.prb.getParameters("tool_target").getValues()[:, -1]
            self.assertLess(np.linalg.norm(points[-1, 4]-target), .005)
            np.testing.assert_allclose(np.linalg.norm(trajectory[3:7], axis=0), 1, atol=1e-10)
            controls = solver.getSolutionDict()["v"]
            for k in range(12):
                predicted = pin.integrate(model, trajectory[:, k], (2./12)*controls[:, k])
                self.assertLess(np.linalg.norm(pin.difference(model, predicted, trajectory[:, k+1])), 1e-7)
            with self.assertRaisesRegex(NotImplementedError, "Native function graphs"):
                solver.save()
            functions = SymbolicFunctionManager()
            fk = functions.addNative("fk", positions)
            pose = functions.addNative("pose", robot.framePose("dagana_1_base"))
            q = cs.MX.sym("q", robot.nq); v = cs.MX.sym("v", robot.nv)
            # Frame positions provide exact Hessians; frame poses do not.
            functions.addCost("exact_fk", [q, v], cs.sumsqr(fk(q)))
            with self.assertRaisesRegex(ValueError, "Hessians"):
                functions.addCost("unsupported_exact_pose", [q, v], cs.sumsqr(pose(q)))

    def test_second_order_correction_keeps_iterates_feasible(self):
        # Nocedal & Wright Ex. 15.4: the curved constraint rejects the full
        # step; the corrected steps stay on the circle, also with the AL.
        def solve(correction, auglag):
            theta = .6
            start = [np.cos(theta), np.sin(theta)]
            problem = Problem(1)
            x = problem.createStateVariable("x", 2)
            u = problem.createInputVariable("u", 2)
            problem.setDynamics(u); problem.setDt(1.)
            problem.setInitialState(start); x.setInitialGuess(np.c_[start, start])
            problem.createFinalConstraint("circle", cs.sumsqr(x) - 1)
            problem.createFinalCost("f", 2*(cs.sumsqr(x) - 1) - x[0])
            problem.createIntermediateCost("reg", 1e-3*cs.sumsqr(u))
            solver = Solver.make_solver("ilqr", problem, {
                "ilqr.max_iter": 200, "ilqr.merit_der_threshold": 1e-10, "ilqr.step_length_threshold": 1e-12,
                "ilqr.hxx_reg": 0., "ilqr.enable_auglag": auglag, "ilqr.second_order_correction": correction})
            log = []
            solver.set_iteration_callback(lambda fp: log.append(
                (fp.iter, fp.accepted, fp.used_correction, fp.constraint_violation)) or True)
            self.assertTrue(solver.solve())
            accepted = [entry for entry in log if entry[1] and entry[0] > 0]
            return (solver.getSolutionDict()["x"][:, -1], sum(entry[2] for entry in accepted),
                    max(entry[3] for entry in accepted))

        reference, corrections, violation = solve(False, False)
        self.assertEqual(corrections, 0)
        self.assertGreater(violation, 1e-2)
        for auglag in (False, True):
            solution, corrections, corrected_violation = solve(True, auglag)
            self.assertGreater(corrections, 10)
            self.assertLess(corrected_violation, 1e-4)
            np.testing.assert_allclose(solution, reference, atol=1e-4)

    def test_sparse_dynamics_matches_dense_backward_pass(self):
        # Sparse A, B (a double integrator: identity and dt blocks, A 19% and
        # B 17% nonzero, below the 25% threshold) take the sparse products; a fully coupled system falls back to dense. Either
        # way the iterates must match the dense backward pass to rounding.
        def solve(sparse, coupled):
            n, dt = 15, .1
            problem = Problem(n, abstract_casadi_type=cs.MX)
            problem.setDt(dt)
            p = problem.createStateVariable("p", 4)
            v = problem.createStateVariable("v", 4)
            a = problem.createInputVariable("a", 4)
            f = problem.createInputVariable("f", 2)  # enters a constraint only
            M = np.full((4, 4), .3) + np.eye(4) if coupled else np.eye(4)
            problem.setDiscreteDynamics(cs.vertcat(M @ p + dt*v + dt**2*a, M @ v + dt*a + (dt*cs.sin(p) if coupled else 0)))
            problem.setInitialState(np.zeros(8))
            problem.createConstraint("couple", a[:2] - f, nodes=range(n))
            problem.createIntermediateResidual("effort", .1*cs.vertcat(a, f))
            problem.createFinalConstraint("goal", p - [1., -.5, .3, .2])
            problem.createFinalResidual("rest", v)
            solver = Solver.make_solver("ilqr", problem, {
                "ilqr.max_iter": 50, "ilqr.enable_gn": True, "ilqr.sparse_dynamics": sparse})
            solver.set_iteration_callback(lambda _: True)
            self.assertTrue(solver.solve())
            return len(solver.ilqr.getIterationHistory()), np.asarray(solver.ilqr.getStateTrajectory())

        for coupled in (False, True):
            dense_iterations, dense = solve(False, coupled)
            sparse_iterations, states = solve(True, coupled)
            self.assertEqual(sparse_iterations, dense_iterations)
            np.testing.assert_allclose(states, dense, atol=1e-10)

    def test_node_merit_weights_keep_full_steps_on_long_horizons(self):
        # A path on the unit circle, constrained at every node: the global
        # merit weight (largest multiplier, times N on the terminal node)
        # rejects steps that curve off the circle more and more as N grows.
        def solve(weights, n=20, globalization="legacy"):
            problem = Problem(n)
            x = problem.createStateVariable("x", 2)
            u = problem.createInputVariable("u", 2)
            problem.setDynamics(u); problem.setDt(1./n)
            problem.setInitialState([1., 0.]); x.setInitialGuess(np.tile([[1.], [0.]], (1, n + 1)))
            problem.createConstraint("circle", cs.sumsqr(x) - 1, nodes=range(1, n + 1))
            problem.createFinalCost("goal", 10*cs.sumsqr(x - [np.cos(2.5), np.sin(2.5)]))
            problem.createIntermediateCost("effort", 1e-2*cs.sumsqr(u))
            solver = Solver.make_solver("ilqr", problem, {
                "ilqr.max_iter": 300, "ilqr.hxx_reg": 0., "ilqr.merit_weights": weights,
                "ilqr.globalization": globalization})
            iterations = []
            solver.set_iteration_callback(lambda fp: iterations.append(fp.iter) or True)
            self.assertTrue(solver.solve())
            states = solver.getSolutionDict()["x"]
            self.assertLess(np.abs(np.sum(states**2, axis=0) - 1).max(), 1e-5)
            return max(iterations), states[:, -1]

        global_iterations, reference = solve("global")
        node_iterations, solution = solve("node")
        np.testing.assert_allclose(solution, reference, atol=1e-4)
        self.assertLessEqual(node_iterations, 20)
        self.assertGreater(global_iterations, 3*node_iterations)
        for weights, globalization in (("maximum", "legacy"), ("node", "lm_merit")):
            with self.assertRaisesRegex(ValueError, "merit_weights"):
                solve(weights, globalization=globalization)

    @unittest.skipUnless(URDF.is_file() and hasattr(pyilqr, "PinocchioModel"),
                         "Requires a Pinocchio-enabled extension and the Kyon URDF")
    def test_exact_residual_hessian_selection(self):
        from horizon.robot import NativeRobot
        from horizon.examples.native_pinocchio_support import initial_configuration
        robot = NativeRobot(URDF)
        q0 = initial_configuration(URDF, robot)

        def solver(selection):
            n = 6
            problem = Problem(n, abstract_casadi_type=cs.MX)
            q = problem.createStateVariable("q", robot.nq)
            v = problem.createInputVariable("v", robot.nv)
            problem.setDt(.1)
            problem.setInitialState(q0)
            q.setInitialGuess(q0)
            problem.setDiscreteDynamics(robot.integrate(q, problem.getDt()*v))
            problem.createIntermediateResidual("effort", .1*v)
            tool = robot.framePositions(["dagana_1_base"], q0).ravel()
            problem.createFinalResidual("target", robot.framePositions(["dagana_1_base"], q).reshape((3, 1))
                                        - (tool + [.05, 0, -.05]).reshape((3, 1)))
            # Frame poses provide no exact Hessian.
            problem.createFinalResidual("pose", .1*(robot.fk("dagana_1_base", q)[:3] - tool.reshape((3, 1))))
            return Solver.make_solver("ilqr", problem, {"ilqr.max_iter": 50, "ilqr.enable_gn": True,
                                                        "ilqr.exact_residual_hessian": selection})

        for selection in (["target"], True, "target"):
            ilqr = solver(selection)
            self.assertTrue(ilqr.solve(), selection)
        with self.assertRaisesRegex(ValueError, "'pose' calls native functions without exact Hessians"):
            solver(["pose"])
        with self.assertRaisesRegex(ValueError, "not native residual costs"):
            solver(["effort"])

    def test_ipopt_gauss_newton_curvature_and_native_threaded_maps(self):
        # Nonzero residual distinguishes GN from the exact squared-cost Hessian.
        for abstract in (cs.SX, cs.MX):
            problem = Problem(2, abstract_casadi_type=abstract)
            x = problem.createStateVariable("x", 1)
            u = problem.createInputVariable("u", 1)
            p = problem.createParameter("target", 1)
            problem.setDt(.5)
            problem.createResidual("nonlinear", x*x-p)
            problem.createCost("scalar", .3*x*x)
            solver = Solver.make_solver("ipopt", problem,
                {"ipopt.print_level": 0, "print_time": False}, gauss_newton=True)
            hessian = solver.opts["hess_lag"]
            values = np.r_[np.full(3, 2.), np.zeros(2)]
            H = np.array(hessian(values, np.full(3, 3.), 1.7, []))
            np.testing.assert_allclose(np.diag(H)[:3], 1.7*(8*4+.6))
            np.testing.assert_allclose(np.diag(H)[3:], 0)
            np.testing.assert_allclose(hessian(values, np.full(3, -8.), 0, []), 0)

        N = 8; dt = .25
        trajectories = []
        for backend in ("ilqr", "ipopt"):
            problem = Problem(N, abstract_casadi_type=cs.MX)
            x = problem.createStateVariable("x", 1)
            u = problem.createInputVariable("u", 1)
            p = problem.createParameter("goal", 1); p.assign(.6)
            problem.setDt(dt); problem.setInitialState([0]); u.setBounds(-3, 3)
            functions = SymbolicFunctionManager()
            z = cs.SX.sym("z")
            square = functions.addNative("square", pyilqr.CasadiFunction(cs.Function("square", [z], [z*z])))
            functions.addResidual("tracking", [x, u, p], cs.vertcat(.2*square(x), u))
            functions.addExpression("dynamics", [x, u], x+dt*u, False)
            if backend == "ilqr":
                problem.createFinalConstraint("endpoint", x-p)
                solver = Solver.make_solver(backend, problem,
                    {"ilqr.enable_gn": True, "ilqr.max_iter": 100, "ilqr.merit_der_threshold": 1e-10},
                    function_manager=functions, dynamics="dynamics")
                solver.ilqr.setResidual(list(range(N)), functions, "tracking")
                solver.set_iteration_callback(lambda result: True)
            else:
                native = functions.asCasadi("tracking", 1, 1)
                dyn = functions.asCasadi("dynamics", 1, 1)
                # Horizon uses threaded CasADi maps; this must never call Python.
                problem.createIntermediateConstraint("dynamics", dyn(x, u)-x.getVarOffset(1))
                problem.createFinalConstraint("endpoint", x-p)
                problem.createIntermediateResidual("tracking", native(x, u, p)/np.sqrt(2*N))
                solver = Solver.make_solver(backend, problem,
                    {"ipopt.print_level": 0, "print_time": False, "ipopt.tol": 1e-10}, gauss_newton=True)
            self.assertTrue(solver.solve())
            trajectories.append((solver.x_opt.copy(), solver.u_opt.copy()))
            p.assign(-.4)
            self.assertTrue(solver.solve())
            self.assertAlmostEqual(solver.x_opt[0, -1], -.4, places=7)
        for a, b in zip(*trajectories):
            np.testing.assert_allclose(a, b, atol=2e-5)

    @unittest.skipUnless(URDF.is_file() and hasattr(pyilqr, "PinocchioModel"),
                         "Requires a Pinocchio-enabled extension and the Kyon URDF")
    def test_native_kyon_ipopt_vs_ilqr(self):
        import pinocchio as pin
        import time
        from horizon.examples.ilqr_native_pinocchio import make_problem
        solutions = []
        for backend in ("ilqr", "ipopt"):
            solver, robot, positions = make_problem(URDF, 12, 2, backend)
            started = time.perf_counter()
            with patch.object(pin, "forwardKinematics", side_effect=AssertionError("Python FK called")), \
                 patch.object(pyilqr.Function, "evaluate", side_effect=AssertionError("Python native callback")), \
                 patch.object(pyilqr.Function, "jacobian", side_effect=AssertionError("Python Jacobian callback")):
                self.assertTrue(solver.solve())
            elapsed = time.perf_counter()-started
            if backend == "ilqr":
                counters = solver.ilqr.getCompatibilitySummary()
                self.assertIsInstance(counters, list)
                for counter in counters:
                    self.assertEqual(set(counter), {"identity", "kind", "count", "reason"})
                    self.assertIsInstance(counter["kind"], int)
                    self.assertGreater(counter["count"], 0)
                    self.assertTrue(counter["reason"])
            q = solver.getSolutionDict()["q"]; v = solver.getSolutionDict()["v"]
            points = np.array([positions.evaluate(state).reshape(3, 5).T for state in q.T])
            target = solver.prb.getParameters("tool_target").getValues()[:, -1]
            error = np.linalg.norm(points[-1, 4]-target)
            drift = np.linalg.norm(points[:, :4]-points[0, :4], axis=-1).max()
            objective = .5*(.05**2*np.sum(v*v)/12 + 100**2*error**2)
            self.assertLess(error, .005); self.assertLess(drift, 1e-7)
            np.testing.assert_allclose(np.linalg.norm(q[3:7], axis=0), 1, atol=1e-8)
            step = robot.step(2./12)
            for k in range(12):
                np.testing.assert_allclose(step.evaluate(np.r_[q[:, k], v[:, k]]), q[:, k+1], atol=2e-7)
            self.assertLess(np.abs(v).max(), 1+1e-7)
            solutions.append((objective, q.copy(), v.copy()))
            print(f"Kyon {backend}: {elapsed:.6f} s, objective={objective:.12g}, target={error:.3g} m, feet={drift:.3g} m")
            # Update a parameter and solve again through the same compiled graph.
            solver.prb.getState().setInitialGuess(q); solver.prb.getInput().setInitialGuess(v)
            solver.prb.getParameters("tool_target").assign(target+[0, .005, 0])
            self.assertTrue(solver.solve())
        self.assertAlmostEqual(solutions[0][0], solutions[1][0], delta=1e-9)
        np.testing.assert_allclose(solutions[0][1], solutions[1][1], atol=5e-4)
        np.testing.assert_allclose(solutions[0][2], solutions[1][2], atol=1e-3)



if __name__ == "__main__":
    unittest.main()
