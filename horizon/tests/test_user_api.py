"""User-facing API: option validation, solutions, summaries, output, viewers."""
import contextlib
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET

import casadi as cs
import numpy as np

from horizon.problem import Problem
from horizon.solvers import Solver, pyilqr
from horizon.solvers.ilqr import option_help
from horizon.summary import node_ranges
from pathlib import Path

KYON = Path(__file__).resolve().parents[1] / "cpp/tests/data/kyon_full_spheres.urdf"


def toy(n=4, bounds=False):
    p = Problem(N=n, abstract_casadi_type=cs.MX)
    p.setDt(.1)
    x = p.createStateVariable("x", 1)
    u = p.createInputVariable("u", 1)
    p.setDiscreteDynamics(x + .1*u)
    p.setInitialState([0.])
    if bounds:
        u.setBounds([-.05], [.05])
    p.createIntermediateResidual("effort", u)
    p.createFinalResidual("target", x - 1)
    return p


class OptionTest(unittest.TestCase):
    def test_misspelled_options_are_rejected_with_a_suggestion(self):
        with self.assertRaisesRegex(ValueError, "did you mean 'ilqr.merit_der_threshold'"):
            Solver.make_solver("ilqr", toy(), {"ilqr.merit_der_treshold": 1e-9})
        with self.assertRaises(ValueError):
            pyilqr.checkOption("ilqr.hxx_regularization")
        pyilqr.checkOption("ilqr.hpipm.arg.mu0")  # HPIPM pass-through

    def test_every_option_is_documented(self):
        rows = pyilqr.optionTable()
        self.assertGreater(len(rows), 60)
        for row in rows:
            self.assertTrue(row["name"].startswith("ilqr.") and row["doc"], row)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            option_help("merit_der")
        self.assertIn("ilqr.merit_der_threshold", out.getvalue())


class SolutionTest(unittest.TestCase):
    def test_solution_is_truthy_and_carries_status_and_trajectories(self):
        solver = Solver.make_solver("ilqr", toy(), {"ilqr.print_level": 0})
        solution = solver.solve()
        self.assertTrue(solution)
        self.assertEqual(solution.status, "converged")
        self.assertEqual(solution["u"].shape, (1, 4))
        self.assertAlmostEqual(solution.dt, .1)
        self.assertIn("converged", str(solution))
        np.testing.assert_allclose(solution["x"], solver.getSolutionDict()["x"])
        limited = Solver.make_solver("ilqr", toy(), {"ilqr.print_level": 0, "ilqr.max_iter": 1,
                                                     "ilqr.merit_der_threshold": 1e-30})
        self.assertIn(limited.solve().status, ("iteration_limit", "converged"))

    def test_print_level_zero_is_silent(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            Solver.make_solver("ilqr", toy(), {"ilqr.print_level": 0}).solve()
        self.assertEqual(out.getvalue(), "")


class SummaryTest(unittest.TestCase):
    def test_node_ranges(self):
        self.assertEqual(node_ranges([0, 1, 2, 5, 7, 8]), "0-2, 5, 7-8")
        self.assertEqual(node_ranges([]), "none")

    def test_summary_lists_terms_and_bound_treatment(self):
        solver = Solver.make_solver("ilqr", toy(bounds=True), {"ilqr.print_level": 0})
        text = solver.summary()
        self.assertIn("residual   effort [1] at 0-3", text)
        self.assertIn("residual   target [1] at 4", text)
        self.assertIn("input  u [1]: bounded at nodes 0-3", text)
        self.assertIn("ignored by the step", text)
        penalized = Solver.make_solver("ilqr", toy(bounds=True), {"ilqr.rho_base": 100.,
                                                                  "ilqr.print_level": 0})
        self.assertIn("quadratic penalty, weight 100.0", penalized.summary())


class VizTest(unittest.TestCase):
    def test_prepare_urdf_removes_the_floating_joint_and_collisions(self):
        from horizon import viz
        with tempfile.TemporaryDirectory() as directory:
            prepared, base = viz.prepare_urdf(KYON, directory)
            root = ET.parse(prepared).getroot()
        self.assertIsNotNone(base)
        self.assertFalse([j for j in root.findall("joint") if j.get("type") == "floating"])
        self.assertFalse(root.findall("link/collision"))
        # links without meshes show their collision spheres
        self.assertTrue(root.findall("link/visual/geometry/sphere"))


def integrator(n, horizon=2., dt_kind="number", bound=None):
    """x+ = x + dt u, integral of 1/2 u^2 plus 1/2 10^2 (x_T - 1)^2."""
    p = Problem(N=n, abstract_casadi_type=cs.MX)
    x = p.createStateVariable("x", 1)
    u = p.createInputVariable("u", 1)
    dt = horizon / n
    if dt_kind == "parameter":
        dt_parameter = p.createParameter("step", 1)
        dt_parameter.assign(dt)
        p.setDt(dt_parameter)
    elif dt_kind == "list":
        p.setDt([dt] * n)
    else:
        p.setDt(dt)
    p.setDiscreteDynamics(x + p.getDt() * u if dt_kind != "list" else x + dt * u)
    p.setInitialState([0.])
    if bound is not None:
        u.setBounds([-bound], [bound])
    p.residual("effort", u)
    p.residual("target", x - 1, weight=10, at="final")
    return p, u


QUIET = {"ilqr.print_level": 0}
HPIPM = {**QUIET, "ilqr.step_solver": "hpipm"}


class TermsTest(unittest.TestCase):
    def test_running_terms_are_time_integrals(self):
        expected = 100 / 201  # the continuous optimum, exact for constant inputs
        for n in (20, 40):
            for dt_kind in ("number", "parameter", "list"):
                with self.subTest(n=n, dt=dt_kind):
                    p, _ = integrator(n, dt_kind=dt_kind)
                    solution = Solver.make_solver("ilqr", p, QUIET).solve()
                    np.testing.assert_allclose(solution["u"], expected, rtol=1e-6)

    def test_ipopt_minimizes_the_same_objective(self):
        p, _ = integrator(20)
        solver = Solver.make_solver("ipopt", p, {"ipopt.print_level": 0, "print_time": 0})
        solver.solve()
        np.testing.assert_allclose(solver.getSolutionDict()["u"], 100 / 201, rtol=1e-6)

    def test_point_and_running_nodes_are_checked(self):
        p, u = integrator(10)
        with self.assertRaisesRegex(ValueError, "final node 10 is a point"):
            p.residual("bad", u, over=range(11))
        with self.assertRaisesRegex(ValueError, "not both"):
            p.residual("bad", u, over=range(3), at=4)

    def test_bounds_need_an_explicit_enforcement_iLQR_can_honour(self):
        p, _ = integrator(20, bound=.3)
        p.enforce_bounds("hard")
        with self.assertRaisesRegex(ValueError, "step_solver = 'hpipm'"):
            Solver.make_solver("ilqr", p, QUIET)
        solution = Solver.make_solver("ilqr", p, HPIPM).solve()
        self.assertLessEqual(np.abs(solution["u"]).max(), .3 + 1e-6)
        p, _ = integrator(20, bound=.3)
        p.enforce_bounds("penalty", weight=1e4)
        solver = Solver.make_solver("ilqr", p, QUIET)
        self.assertEqual(solver.opts["ilqr.rho_base"], 1e4)
        with self.assertRaisesRegex(ValueError, "IPOPT enforces"):
            Solver.make_solver("ipopt", p, {"ipopt.print_level": 0, "print_time": 0})

    def test_inequality_enforcement(self):
        for enforce, opts in (("hard", HPIPM), ("soft", HPIPM), ("penalty", QUIET)):
            with self.subTest(enforce=enforce):
                p, u = integrator(20)
                weight = None if enforce == "hard" else 1e3
                p.inequality("speed", u, upper=.3, nodes="running", enforce=enforce, weight=weight)
                solution = Solver.make_solver("ilqr", p, opts).solve()
                slack = 1e-6 if enforce == "hard" else .05
                self.assertLessEqual(solution["u"].max(), .3 + slack)
                self.assertIn(f"speed", Solver.make_solver("ilqr", p, opts).summary())
        p, u = integrator(20)
        p.inequality("speed", u, upper=.3, nodes="running")
        with self.assertRaisesRegex(ValueError, "enforce='hard'"):
            Solver.make_solver("ilqr", p, QUIET)

    def test_summary_states_the_convention(self):
        p, _ = integrator(10)
        text = p.summary()
        self.assertIn("effort [1] at 0-9; integral of dt * 1/2 w^2 |r|^2, w = 1", text)
        self.assertIn("target [1] at 10; 1/2 w^2 |r|^2 per node, w = 10", text)


class ModellingHelpersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from horizon.examples.native.support import standing_configuration
        from horizon.robot import NativeRobot
        cls.robot = NativeRobot(KYON)
        cls.q0 = standing_configuration(cls.robot)

    def test_frame_views(self):
        tool = self.robot.frame("dagana_1_base")
        np.testing.assert_allclose(np.asarray(tool.position(self.q0)).ravel(),
                                   np.asarray(self.robot.framePositions(["dagana_1_base"], self.q0)).ravel())
        pose = np.asarray(tool.pose(self.q0)).ravel()
        np.testing.assert_allclose(np.asarray(tool.orientation_error(self.q0, pose[3:])).ravel(), 0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(tool.pose_error(self.q0, pose)).ravel(), 0, atol=1e-12)

    def test_kinematic_template_and_preset(self):
        from horizon import templates
        prb, q, v = templates.kinematic(self.robot, 10, .1, self.q0, joint_limits=True, velocity_limit=1.)
        tool = self.robot.frame("dagana_1_base")
        target = np.asarray(tool.position(self.q0)).ravel() + [.2, 0, .1]
        prb.residual("effort", v, weight=.1)
        prb.residual("reach", tool.position(q) - target, weight=10, at="final")
        with self.assertRaisesRegex(ValueError, "no preset 'fast'"):
            Solver.make_solver("ilqr", prb, preset="fast")
        prb.enforce_bounds("penalty", weight=1e3)
        solver = Solver.make_solver("ilqr", prb, {"ilqr.print_level": 0, "ilqr.max_iter": 50}, preset="offline")
        self.assertTrue(solver.opts["ilqr.enable_gn"])
        self.assertEqual(solver.opts["ilqr.max_iter"], 50)
        text = solver.summary()
        self.assertIn("Preset offline: enable_gn=True", text)
        self.assertIn("quadratic penalty, weight 1000", text)
        solution = solver.solve()
        self.assertTrue(solution)
        error = np.linalg.norm(np.asarray(tool.position(solution["q"][:, -1])).ravel() - target)
        self.assertLess(error, .01)

    def test_contact_template(self):
        from horizon import templates
        contacts = [f"contact_{i}" for i in range(1, 5)]
        model = templates.contact_dynamics(self.robot, 5, .05, self.q0, contacts)
        self.assertEqual(model.tau.getDim(), self.robot.nv - 6)
        self.assertEqual(model.forces.shape[0], 12)
        cone = templates.friction_pyramid(model.forces, .5)
        self.assertEqual(cone.shape[0], 20)
        self.assertIn("discrete", model.problem.summary())


if __name__ == "__main__":
    unittest.main()
