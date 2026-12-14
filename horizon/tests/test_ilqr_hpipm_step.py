"""iLQR with the structured QP step (ilqr.step_solver = hpipm): inequalities
on every node, hard input bounds and soft (slack) rows, against IPOPT on the
same multiple-shooting problem; equality-only problems against the Riccati
step; and the option and registration checks."""
import importlib.util
import os
import sys
import unittest

import casadi as cs
import numpy as np

if os.environ.get("HORIZON_PYILQR_EXTENSION"):
    spec = importlib.util.spec_from_file_location("horizon.solvers.pyilqr", os.environ["HORIZON_PYILQR_EXTENSION"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module

from horizon.problem import Problem
from horizon.solvers import Solver, pyilqr

HAVE_HPIPM = "hpipm" in pyilqr.availableOcpQpSolvers()
CENTER, RADIUS, GOAL = np.array([1., .02]), .4, np.array([2., 0.])


def obstacle_problem(N=30, T=3., amax=1.5, obstacle=True):
    """A planar double integrator from rest at the origin to rest at GOAL,
    around a disc (an inequality on nodes 1..N), with input bounds."""
    problem = Problem(N, abstract_casadi_type=cs.MX)
    p = problem.createStateVariable("p", 2)
    v = problem.createStateVariable("v", 2)
    a = problem.createInputVariable("a", 2)
    dt = T / N
    problem.setDiscreteDynamics(cs.vertcat(p + dt * v + .5 * dt**2 * a, v + dt * a))
    problem.setDt(dt)
    for var in (p, v):
        var.setBounds([0., 0.], [0., 0.], nodes=0)
        var.setInitialGuess([0., 0.])
    a.setBounds([-amax, -amax], [amax, amax])
    problem.createIntermediateResidual("effort", 1e-1 * a)
    problem.createFinalResidual("goal", 10 * (p - GOAL))
    problem.createFinalResidual("stop", 10 * v)
    if obstacle:
        problem.createConstraint("obstacle", cs.sumsqr(p - CENTER) - RADIUS**2,
                                 nodes=range(1, N + 1), bounds=dict(lb=0., ub=np.inf))
    return problem


def ilqr_options(step_solver="hpipm", **extra):
    return {"ilqr.step_solver": step_solver, "ilqr.enable_gn": True, "ilqr.max_iter": 100,
            "ilqr.merit_der_threshold": 1e-8, "ilqr.step_length_threshold": 1e-10, **extra}


def objective(sol):
    """The problem's cost with Horizon's scaling (sum of squared residuals)."""
    return (100 * np.sum((sol["p"][:, -1] - GOAL)**2) + 100 * np.sum(sol["v"][:, -1]**2)
            + 1e-2 * np.sum(sol["a"]**2))


def clearance(sol):
    return np.linalg.norm(sol["p"] - CENTER[:, None], axis=0) - RADIUS


def solve(problem, options, soft=None):
    solver = Solver.make_solver("ilqr", problem, options)
    solver.set_iteration_callback(lambda _: True)
    if soft is not None:
        solver.ilqr.setInequalitySoftness("obstacle", *soft)
    ok = solver.solve()
    return ok, solver.getSolutionDict(), solver


def ipopt_solution(problem):
    solver = Solver.make_solver("ipopt", problem, {"ipopt.print_level": 0, "print_time": 0, "ipopt.tol": 1e-10})
    solver.solve()
    return solver.getSolutionDict()


@unittest.skipUnless(HAVE_HPIPM, "built without HORIZON_WITH_HPIPM")
class HpipmStep(unittest.TestCase):
    def test_hard_inequalities_and_bounds_match_ipopt(self):
        for amax in (1.5, .6):  # input bounds inactive, then active
            with self.subTest(amax=amax):
                ok, sol, solver = solve(obstacle_problem(amax=amax), ilqr_options())
                self.assertTrue(ok)
                reference = ipopt_solution(obstacle_problem(amax=amax))
                self.assertAlmostEqual(objective(sol), objective(reference), delta=1e-5 * (1 + objective(reference)))
                self.assertGreater(clearance(sol).min(), -1e-7)
                self.assertLessEqual(np.abs(sol["a"]).max(), amax + 1e-9)
                info = solver.ilqr.getOcpQpInfo()
                self.assertEqual(info["backend"], "hpipm")
                self.assertGreater(info["calls"], 0)
                self.assertEqual(info["failures"], 0)
                self.assertEqual(info["rows"], 30 + 2 * 30)  # obstacle rows and input boxes
                self.assertGreater(info["active_rows"], 0)
        # with active bounds the solution is unique: trajectories agree too
        np.testing.assert_allclose(sol["p"], reference["p"], atol=1e-5)

    def test_soft_rows(self):
        _, hard, _ = solve(obstacle_problem(), ilqr_options())
        # an L1 weight above the multipliers is exact: the hard solution
        ok, exact, _ = solve(obstacle_problem(), ilqr_options(), soft=(1e3, 0.))
        self.assertTrue(ok)
        np.testing.assert_allclose(exact["p"], hard["p"], atol=1e-6)
        # weak weights trade violation for cost
        for weights in ((.1, 0.), (0., 10.)):
            with self.subTest(weights=weights):
                ok, sol, _ = solve(obstacle_problem(), ilqr_options(), soft=weights)
                self.assertTrue(ok)
                self.assertLess(clearance(sol).min(), -.1)
                self.assertLess(objective(sol), objective(hard) - .05)

    def test_elastic_retry(self):
        # Nodes guessed at the disc's center: the gradient of the row is zero
        # there, so its linearization is infeasible. Without the elastic
        # retry no QP is solved; with it the solve reaches the hard optimum.
        _, hard, _ = solve(obstacle_problem(), ilqr_options())
        for elastic in (0., 100.):
            with self.subTest(elastic=elastic):
                problem = obstacle_problem()
                guess = np.tile(CENTER[:, None], (1, 31))
                guess[:, 0] = 0
                problem.getVariables("p").setInitialGuess(guess)
                ok, sol, solver = solve(problem, ilqr_options(**{"ilqr.hpipm.elastic": elastic}))
                info = solver.ilqr.getOcpQpInfo()
                if elastic == 0:
                    self.assertFalse(ok)
                    self.assertEqual(info["failures"], info["calls"])
                else:
                    self.assertTrue(ok)
                    self.assertGreater(info["elastic"], 0)
                    self.assertGreater(clearance(sol).min(), -1e-7)
                    self.assertAlmostEqual(objective(sol), objective(hard), delta=1e-5)

    def test_equality_only_matches_riccati(self):
        # no inequalities and no input bounds: the QP is the Riccati step's
        results = []
        for step_solver in ("riccati", "hpipm"):
            ok, sol, _ = solve(obstacle_problem(amax=np.inf, obstacle=False), ilqr_options(step_solver))
            self.assertTrue(ok)
            results.append(sol)
        for name in ("p", "v", "a"):
            np.testing.assert_allclose(results[1][name], results[0][name], atol=1e-8)

    def test_eliminated_equalities_match_the_full_qp(self):
        # equality rows removed before HPIPM (ilqr.hpipm.eliminate) against
        # the same QPs with the rows passed to HPIPM: an input row (a basic
        # input whose bound becomes a general row), a state row deferred
        # through the dynamics, fixed inputs (equality boxes), with the
        # obstacle rows and input bounds active. The histories include the
        # merit weight mu_c, which uses the recovered multipliers.
        for free_start in (False, True):
            with self.subTest(free_start=free_start):
                runs = []
                for eliminate in (0, 1):
                    problem = obstacle_problem(amax=1.)
                    p, a = problem.getVariables("p"), problem.getVariables("a")
                    problem.createConstraint("coupled", a[0] - 2 * a[1], nodes=range(5, 10))
                    problem.createConstraint("via", p - np.array([1., .6]), nodes=15)
                    a.setBounds([.3, .3], [.3, .3], nodes=2)
                    if free_start:
                        # the position at node 0 is part of the step, and the
                        # rows sent back to node 0 fix two of its components
                        p.setBounds([-1., -1.], [1., 1.], nodes=0)
                        problem.createResidual("start", p, nodes=0)
                    ok, sol, solver = solve(problem, ilqr_options(**{"ilqr.hpipm.eliminate": eliminate}))
                    self.assertTrue(ok)
                    history = [(h.cost, h.constraint_violation, h.step_length, h.mu_c)
                               for h in solver.ilqr.getIterationHistory()]
                    runs.append((sol, history))
                (full, h_full), (reduced, h_reduced) = runs
                self.assertEqual(len(h_full), len(h_reduced))
                h_full, h_reduced = np.array(h_full), np.array(h_reduced)
                np.testing.assert_allclose(h_reduced[:, 0], h_full[:, 0], rtol=1e-7)  # cost
                np.testing.assert_allclose(h_reduced[:, 1], h_full[:, 1], rtol=1e-5, atol=1e-8)
                np.testing.assert_allclose(h_reduced[:, 2], h_full[:, 2], rtol=1e-4, atol=1e-4)
                # mu_c: at the converged iterate the multipliers are only
                # determined to the QP tolerance (both paths move ~10% from
                # tolerance 1e-8 to 1e-12)
                np.testing.assert_allclose(h_reduced[:, 3], h_full[:, 3], rtol=1e-3)
                for name in ("p", "v", "a"):
                    # both stop on the merit derivative threshold
                    np.testing.assert_allclose(reduced[name], full[name], atol=1e-5)
                np.testing.assert_allclose(reduced["p"][:, 15], [1., .6], atol=1e-6)
                np.testing.assert_allclose(reduced["a"][0, 5:10], 2 * reduced["a"][1, 5:10], atol=1e-6)
                np.testing.assert_allclose(reduced["a"][:, 2], [.3, .3], atol=1e-9)
                self.assertGreater(clearance(reduced)[1:].min(), -1e-6)
                self.assertLess(np.abs(reduced["a"]).max(), 1. + 1e-6)

    def test_option_checks(self):
        with self.assertRaises(ValueError):
            Solver.make_solver("ilqr", obstacle_problem(), ilqr_options(**{"ilqr.enable_auglag": 1}))
        with self.assertRaises(ValueError):
            Solver.make_solver("ilqr", obstacle_problem(), ilqr_options("qp"))
        solver = Solver.make_solver("ilqr", obstacle_problem(), ilqr_options())
        with self.assertRaises(ValueError):
            solver.ilqr.setInequalitySoftness("obstacle", -1., 0.)
        with self.assertRaises(ValueError):
            solver.ilqr.setInequalitySoftness("no_such_constraint", 1., 0.)

    def test_inequalities_beyond_node_one_need_hpipm(self):
        with self.assertRaises(ValueError):
            Solver.make_solver("ilqr", obstacle_problem(), ilqr_options("riccati", **{"ilqr.initial_state_qp": "daqp"})
                               if "daqp" in pyilqr.availableQpSolvers() else ilqr_options("riccati"))

    def test_node_dependent_bounds_are_rejected(self):
        problem = obstacle_problem(obstacle=False)
        p = problem.getVariables("p")
        c = problem.createConstraint("box", p[0], nodes=range(1, 31))
        c.setBounds(-1., 1.)
        c.setBounds(-2., 2., nodes=5)
        with self.assertRaises(ValueError):
            Solver.make_solver("ilqr", problem, ilqr_options())


if __name__ == "__main__":
    unittest.main()
