"""Collision clearances as batched iLQR inequality rows on the device
(DeviceCollisionConstraint, IterativeLQR.setBatchedInequality): values and
tangent Jacobians against the CasADi rows of the reaching benchmark, the
Jacobian screening, and the HPIPM step with device rows against the same
problem with CPU rows."""
import gc
import unittest

import numpy as np

try:
    import casadi as cs
    from horizon.solvers import pyilqr
    from horizon.examples.native import reaching_benchmark as rb
    from horizon.examples.native.reaching_scene import (CASES, KS_SHARPNESS, _link_groups,
                                                        _self_clearance, _soft_minimum)
    from horizon.collision import environment_collision
    AVAILABLE = (hasattr(pyilqr, "KokkosRuntime") and hasattr(pyilqr, "DeviceCollisionConstraint")
                 and "hpipm" in pyilqr.availableOcpQpSolvers())
except ImportError:  # pragma: no cover
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "needs pyilqr with Kokkos, Pinocchio and HPIPM")
class DeviceCollisionRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = pyilqr.KokkosRuntime()
        rb.MODEL, rb.POSE, rb.CASE_SET = "kinematic", False, CASES

    @classmethod
    def tearDownClass(cls):
        gc.collect()  # device objects must go before the runtime
        del cls.runtime

    def setUp(self):
        self.robot, _, _, self.context = rb.build(CASES["pillar"], "ilqr", "hard", 4, 1.)

    def tearDown(self):
        del self.robot, self.context
        gc.collect()

    def configurations(self, count, seed=0):
        rng = np.random.default_rng(seed)
        q0 = self.context["q0"]
        out = []
        for _ in range(count):
            dq = np.concatenate([.05*rng.standard_normal(6), .3*rng.standard_normal(self.robot.nv - 6)])
            out.append(self.integrate(q0, dq))
        return np.array(out).T

    def integrate(self, q, dq):
        return np.asarray(cs.DM(self.robot.integrate(cs.DM(q), cs.DM(dq)))).ravel()

    def rows(self):
        c, robot = self.context, self.robot
        groups = _link_groups(c["full"], c["pairs"])
        q = cs.MX.sym("q", robot.nq)
        cpu = {
            "self": cs.Function("s", [q], [_soft_minimum(_self_clearance(robot, q, c["full"], c["pairs"]),
                                                         groups)]),
            "env": cs.Function("e", [q], [environment_collision(robot, q, c["upper"], c["sdf"])])}
        device = {
            "self": robot.raw.deviceCollisionConstraint(spheres=c["full"].native, pairs=c["pairs"],
                                                        groups=groups, sharpness=KS_SHARPNESS),
            "env": robot.raw.deviceCollisionConstraint(spheres=c["upper"].native, pairs=[],
                                                       grid=c["sdf"])}
        return cpu, device

    def test_values_and_jacobians_match_casadi_rows(self):
        cpu, device = self.rows()
        Q = self.configurations(3)
        for name in ("self", "env"):
            values, rows, jacobians = device[name].evaluate(Q, True)
            self.assertEqual(values.shape, (device[name].rows, 3))
            for k in range(3):
                reference = np.asarray(cpu[name](Q[:, k])).ravel()
                np.testing.assert_allclose(values[:, k], reference, atol=1e-12)
                self.assertEqual(list(rows[k]), list(range(reference.size)))
                eps, J = 1e-6, np.zeros((reference.size, self.robot.nv))
                for a in range(self.robot.nv):
                    e = np.zeros(self.robot.nv)
                    e[a] = eps
                    J[:, a] = (np.asarray(cpu[name](self.integrate(Q[:, k], e))).ravel()
                               - np.asarray(cpu[name](self.integrate(Q[:, k], -e))).ravel())/(2*eps)
                np.testing.assert_allclose(jacobians[k], J, atol=1e-6*max(1., np.abs(J).max()))
        del device
        gc.collect()

    def test_jacobians_only_below_the_threshold(self):
        _, device = self.rows()
        Q = self.configurations(4, seed=1)
        full_values, _, full_jacobians = device["self"].evaluate(Q, True)
        device["self"].set_jacobian_threshold(.08)
        values, rows, jacobians = device["self"].evaluate(Q, True)
        np.testing.assert_array_equal(values, full_values)
        for k in range(4):
            expected = np.flatnonzero(values[:, k] <= .08)
            self.assertGreater(len(expected), 0)
            self.assertLess(len(expected), device["self"].rows)
            np.testing.assert_array_equal(rows[k], expected)
            np.testing.assert_array_equal(jacobians[k], full_jacobians[k][expected])
        del device
        gc.collect()

    def solve(self, device_rows, soft=None, iterations=4):
        from horizon.solvers import Solver
        robot, problem, _, context = rb.build(CASES["pillar"], "ilqr", "hard", 6, 1., device_rows=device_rows)
        opts = {**rb.ILQR_BASE, "ilqr.max_iter": iterations, "ilqr.n_threads": 1,
                "ilqr.step_solver": "hpipm", "ilqr.hpipm.screening": .1,
                # with the equality rows eliminated the QPs break ties in
                # directions without cost (huu_reg 0) by row order: compare
                # the rows on the QPs with the equalities
                "ilqr.hpipm.eliminate": 0}
        solver = Solver.make_solver(type="ilqr", prb=problem, opts=opts)
        solver.set_iteration_callback(lambda _: True)
        for name, (rows, margin) in context["rows"].items():
            solver.ilqr.setBatchedInequality(list(range(1, 7)), name, rows, np.full(rows.rows, margin),
                                             np.full(rows.rows, np.inf))
        if soft is not None:
            for name in ("self_collision", "environment"):
                solver.ilqr.setInequalitySoftness(name, *soft)
        solver.solve()
        X = np.array(solver.ilqr.getStateTrajectory())
        history = [h.cost for h in solver.ilqr.getIterationHistory()]
        del solver, problem, context
        gc.collect()
        return X, history

    def test_hpipm_step_matches_cpu_rows(self):
        for soft in (None, (100., 2e4)):
            with self.subTest(soft=soft):
                X_cpu, h_cpu = self.solve(False, soft)
                X_dev, h_dev = self.solve(True, soft)
                self.assertEqual(len(h_cpu), len(h_dev))
                np.testing.assert_allclose(h_dev, h_cpu, rtol=1e-7)
                # the slack penalties sum in a different order: ~1e-6
                np.testing.assert_allclose(X_dev, X_cpu, atol=1e-7 if soft is None else 1e-5)

    def test_registration_checks(self):
        from horizon.solvers import Solver
        robot, problem, _, context = rb.build(CASES["pillar"], "ilqr", "hard", 4, 1., device_rows=True)
        rows, margin = context["rows"]["environment"]
        lb, ub = np.full(rows.rows, margin), np.full(rows.rows, np.inf)
        _, soft_problem, _, _ = rb.build(CASES["pillar"], "ilqr", "soft", 4, 1.)
        riccati = Solver.make_solver(type="ilqr", prb=soft_problem, opts={**rb.ILQR_BASE, "ilqr.max_iter": 1})
        with self.assertRaisesRegex(ValueError, "hpipm"):
            riccati.ilqr.setBatchedInequality([1, 2], "environment", rows, lb, ub)
        hpipm = Solver.make_solver(type="ilqr", prb=problem,
                                   opts={**rb.ILQR_BASE, "ilqr.max_iter": 1, "ilqr.step_solver": "hpipm"})
        with self.assertRaisesRegex(ValueError, "infinite upper"):
            hpipm.ilqr.setBatchedInequality([1, 2], "environment", rows, lb, lb + 1)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            hpipm.ilqr.setBatchedInequality([1, 2], "environment", rows, lb[1:], ub[1:])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            hpipm.ilqr.setBatchedInequality([1, 2], "feet", rows, lb, ub)  # an existing constraint
        hpipm.ilqr.setBatchedInequality([1, 2], "environment", rows, lb, ub)
        hpipm.ilqr.setInequalitySoftness("environment", 1., 0.)
        del riccati, hpipm, rows, context, soft_problem
        gc.collect()

    def _reach(self, backend_weight=1.):
        from horizon import templates
        robot, c, n = self.robot, self.context, 8
        problem, q, v = templates.kinematic(robot, n, .1, c["q0"])
        tool = robot.frame("dagana_1_base")
        target = np.asarray(tool.position(c["q0"])).ravel() + [.25, .1, .1]
        problem.residual("effort", v)
        problem.residual("reach", tool.position(q) - target, weight=20, at="final")
        env = robot.raw.deviceCollisionCost(spheres=c["upper"].native, pairs=[], grid=c["sdf"],
                                            weight=1e3, margin=.05, smoothing=.005, state_size=robot.nq)
        problem.device_cost("environment", env, robot=robot, q=q, weight=2., over=range(1, n))
        problem.device_cost("environment_final", env, robot=robot, q=q, weight=1., at="final")
        return problem, q, v

    def test_device_costs_follow_the_time_convention_on_both_backends(self):
        from horizon.solvers import Solver
        problem, q, v = self._reach()
        solution = Solver.make_solver("ilqr", problem, {"ilqr.print_level": 0, "ilqr.max_iter": 100},
                                      preset="offline").solve()
        self.assertTrue(solution)
        self.assertIn("integral of dt * w c, w = 2", problem.summary())
        # IPOPT's objective at iLQR's optimum: the same function, scaled alike.
        problem, q, v = self._reach()
        q.setInitialGuess(solution["q"])
        v.setInitialGuess(solution["v"])
        ipopt = Solver.make_solver("ipopt", problem, {"ipopt.print_level": 0, "print_time": 0,
                                                      "ipopt.max_iter": 0})
        ipopt.solve()
        self.assertAlmostEqual(ipopt.objective, solution.cost, delta=1e-10 * solution.cost)
        self.assertGreater(solution.cost, .5)  # the collision cost is active (0.04 without it)
        del ipopt, problem, q, v
        gc.collect()

    def test_device_inequality_rows(self):
        from horizon.solvers import Solver
        from horizon.examples.native.reaching_scene import ENV_MARGIN
        robot, c = self.robot, self.context
        problem, q, v = self._reach()
        rows = robot.raw.deviceCollisionConstraint(spheres=c["upper"].native, pairs=[], grid=c["sdf"])
        problem.device_inequality("clearance", rows, ENV_MARGIN, robot=robot, q=q, nodes=range(1, 9),
                                  enforce="soft", weight=100.)
        with self.assertRaisesRegex(ValueError, "needs ilqr.step_solver = 'hpipm'"):
            Solver.make_solver("ilqr", problem, {"ilqr.print_level": 0})
        with self.assertRaisesRegex(ValueError, "IPOPT does not take device rows"):
            Solver.make_solver("ipopt", problem, {"ipopt.print_level": 0, "print_time": 0})
        solver = Solver.make_solver("ilqr", problem, {"ilqr.print_level": 0, "ilqr.max_iter": 100},
                                    preset="hpipm")
        self.assertTrue(solver.solve())
        self.assertIn("device ineq clearance", solver.summary())
        del solver, problem, q, v, rows
        gc.collect()


if __name__ == "__main__":
    unittest.main()
