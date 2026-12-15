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


if __name__ == "__main__":
    unittest.main()
