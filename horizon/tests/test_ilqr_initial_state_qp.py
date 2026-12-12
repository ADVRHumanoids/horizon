"""iLQR's QP of node 0 (ilqr.initial_state_qp), for every compiled-in backend:
hard bounds and node-0 inequalities on a free initial state, and with a fixed
initial state hard input bounds of node 0 and inequalities on nodes 0 and 1."""
import importlib.util
import os
import sys
import unittest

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

BACKENDS = list(pyilqr.availableQpSolvers())


def single_node(upper_sum=1., x0_upper=.3, with_sum=True):
    """min |x - (2, 2)|^2  s.t.  x0 + x1 <= upper_sum,  x0 <= x0_upper (a state bound).

    The state is node 0 of an N = 1 problem without dynamics (x+ = x) and a
    free initial state, so iLQR's initial-state step is the whole solver."""
    problem = Problem(1, abstract_casadi_type=cs.MX)
    x = problem.createStateVariable("x", 2)
    u = problem.createInputVariable("u", 1)
    problem.setDiscreteDynamics(x)  # x+ = x: node 0 is the whole problem
    problem.setDt(1.)
    x.setBounds([-10., -10.], [x0_upper, 10.])
    x.setInitialGuess([0., 0.])
    problem.createResidual("target", x - 2., nodes=[0])
    problem.createIntermediateResidual("u", 1e-3*u)
    total = None
    if with_sum:
        total = problem.createConstraint("sum", x[0] + x[1], nodes=[0])
        total.setBounds(-np.inf, upper_sum)
    return problem, x, total


def velocity_step(n=1, umax=.5, effort=1e-4):
    """min |x_N - (2, 2)|^2 (+ a small input cost), x+ = x + u, x0 = 0 fixed, |u| <= umax:
    one step of velocity IK when n = 1."""
    problem = Problem(n, abstract_casadi_type=cs.MX)
    x = problem.createStateVariable("x", 2)
    u = problem.createInputVariable("u", 2)
    problem.setDynamics(u)
    problem.setDt(1.)
    x.setBounds([0., 0.], [0., 0.], nodes=0)
    x.setInitialGuess([0., 0.])
    u.setBounds([-umax, -umax], [umax, umax])
    problem.createResidual("target", x - 2., nodes=[n])
    problem.createIntermediateResidual("u", effort*u)
    return problem, x, u, None


def options(backend, **extra):
    # Default stopping thresholds: tighter ones than the QP accuracy (1e-6 for
    # ProxQP) make the line search fail at the optimum and grow hxx_reg.
    return {"ilqr.initial_state_qp": backend, "ilqr.enable_gn": True, "ilqr.max_iter": 20, **extra}


@unittest.skipUnless(BACKENDS, "built without HORIZON_WITH_QP")
class InitialStateQp(unittest.TestCase):
    def test_bound_and_inequality_are_hard(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                problem, x, _ = single_node()
                solver = Solver.make_solver("ilqr", problem, options(backend))
                solver.set_iteration_callback(lambda _: True)
                solver.solve()
                # Projection of (2, 2): the bound x0 <= .3 and the sum <= 1 are active.
                np.testing.assert_allclose(solver.getSolutionDict()["x"][:, 0], [.3, .7], atol=1e-5)
                info = solver.ilqr.getInitialStateQpInfo()
                self.assertEqual(info["backend"], backend)
                self.assertGreater(info["calls"], 0)
                self.assertEqual(info["failures"], 0)
                self.assertEqual(info["active_rows"], 2)

    def test_changed_inequality_bounds_reach_the_solver(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                problem, x, total = single_node()
                solver = Solver.make_solver("ilqr", problem, options(backend))
                solver.set_iteration_callback(lambda _: True)
                solver.solve()
                total.setBounds(-np.inf, .5)
                x.setInitialGuess(solver.getSolutionDict()["x"])
                solver.solve()
                np.testing.assert_allclose(solver.getSolutionDict()["x"][:, 0], [.25, .25], atol=1e-5)

    def test_without_the_qp_the_bound_is_a_penalty(self):
        # Reference behaviour: the KKT step cannot take the inequality, and the
        # state bound is only penalized.
        problem, x, _ = single_node(with_sum=False)
        solver = Solver.make_solver("ilqr", problem, {"ilqr.enable_gn": True, "ilqr.max_iter": 20,
                                                     "ilqr.rho_base": 10.})
        solver.set_iteration_callback(lambda _: True)
        solver.solve()
        self.assertGreater(solver.getSolutionDict()["x"][0, 0], .3 + 1e-3)

    def test_inequality_after_node_one_is_rejected(self):
        problem = Problem(3)
        x = problem.createStateVariable("x", 1)
        u = problem.createInputVariable("u", 1)
        problem.setDynamics(u)
        problem.setDt(1.)
        problem.createIntermediateResidual("u", u)
        constraint = problem.createConstraint("late", x, nodes=[2])
        constraint.setBounds(-1., 1.)
        with self.assertRaisesRegex(ValueError, "node 0 or node 1"):
            Solver.make_solver("ilqr", problem, options(BACKENDS[0]))

    def test_fixed_initial_state_input_bounds_are_hard(self):
        # Velocity IK: x+ = x + u, x0 fixed, target far away: |u| <= .5 binds.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                problem, x, u, _ = velocity_step()
                solver = Solver.make_solver("ilqr", problem, options(backend))
                solver.set_iteration_callback(lambda _: True)
                solver.solve()
                solution = solver.getSolutionDict()
                np.testing.assert_allclose(solution["u"][:, 0], [.5, .5], atol=1e-5)
                np.testing.assert_allclose(solution["x"][:, 0], [0., 0.], atol=1e-12)
                info = solver.ilqr.getInitialStateQpInfo()
                self.assertGreater(info["calls"], 0)
                self.assertEqual(info["failures"], 0)
                self.assertEqual(info["active_rows"], 2)

    def test_fixed_initial_state_without_the_qp_the_input_bound_is_a_penalty(self):
        problem, x, u, _ = velocity_step()
        solver = Solver.make_solver("ilqr", problem, {"ilqr.enable_gn": True, "ilqr.max_iter": 20,
                                                     "ilqr.rho_base": 10.})
        solver.set_iteration_callback(lambda _: True)
        solver.solve()
        self.assertGreater(solver.getSolutionDict()["u"][0, 0], .5 + 1e-3)

    def test_fixed_initial_state_inequalities_on_nodes_zero_and_one(self):
        for backend in BACKENDS:
            for node, bound, expected in ((0, .4, [.2, .2]), (1, .6, [.3, .3])):
                with self.subTest(backend=backend, node=node):
                    # node 0: u0 + u1 <= .4; node 1: x1[0] + x1[1] <= .6
                    problem, x, u, _ = velocity_step()
                    value = (u[0] + u[1]) if node == 0 else (x[0] + x[1])
                    problem.createConstraint("sum", value, nodes=[node]).setBounds(-np.inf, bound)
                    solver = Solver.make_solver("ilqr", problem, options(backend))
                    solver.set_iteration_callback(lambda _: True)
                    solver.solve()
                    np.testing.assert_allclose(solver.getSolutionDict()["x"][:, 1], expected, atol=1e-5)
                    self.assertEqual(solver.ilqr.getInitialStateQpInfo()["failures"], 0)

    def test_fixed_initial_state_node_one_inequality_on_a_longer_horizon(self):
        # The QP constrains the first step only; the rest of the horizon is free.
        # A real input cost: else the first step barely changes the cost (the
        # later steps reach the target anyway) and any feasible one is optimal
        # to ProxQP's accuracy.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                problem, x, u, _ = velocity_step(n=3, umax=10., effort=.1)
                problem.createConstraint("sum", x[0] + x[1], nodes=[1]).setBounds(-np.inf, .6)
                solver = Solver.make_solver("ilqr", problem, options(backend))
                solver.set_iteration_callback(lambda _: True)
                solver.solve()
                xs = solver.getSolutionDict()["x"]
                self.assertAlmostEqual(xs[0, 1] + xs[1, 1], .6, delta=1e-5)
                self.assertGreater(xs[0, -1], 1.9)

    def test_unknown_backend_is_rejected(self):
        problem, _, _ = single_node()
        with self.assertRaises(Exception):
            Solver.make_solver("ilqr", problem, options("no_such_qp"))


if __name__ == "__main__":
    unittest.main()
