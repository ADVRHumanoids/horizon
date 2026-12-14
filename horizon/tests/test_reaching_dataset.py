"""Generated reaching datasets (examples/native/reaching_dataset.py): config
checks, sampling, the dataset file, and a small end-to-end generation."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from horizon.examples.native import reaching_dataset as rd
from horizon.examples.native.reaching_scene import CASES

SCRIPT = Path(rd.__file__)


def config(**templates):
    return rd.validate_config({"format": 1, "seed": 3, "templates": templates or {
        "pillar": {"count": 2, "shift": [[-.05, -.1, 0], [.1, .1, 0]], "jitter": [.05, .05, .1]}}})


class Config(unittest.TestCase):
    def test_defaults_are_filled(self):
        c = config()
        self.assertEqual(c["witness"]["restarts"], 30)
        self.assertEqual(c["start_clearance"], .03)

    def test_bad_configs_are_rejected(self):
        for templates, message in (({"no_such_case": {"count": 1}}, "not a curated case"),
                                   ({"unreachable": {"count": 1}}, "unreachable"),
                                   ({"pillar": {"count": 1, "shift": [[0, 0, 1], [0, 0, 0]]}}, "lower <= upper"),
                                   ({"pillar": {"count": 1, "jitter": [-1, 0, 0]}}, "non-negative")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                config(**templates)
        with self.assertRaisesRegex(ValueError, "format"):
            rd.validate_config({"format": 0, "templates": {"pillar": {}}})

    def test_the_default_config_is_valid(self):
        c = rd.load_config(rd.DEFAULT_CONFIG)
        self.assertGreater(sum(spec["count"] for spec in c["templates"].values()), 0)


class Sampling(unittest.TestCase):
    def test_a_case_depends_on_its_seed_template_and_index_only(self):
        spec = config()["templates"]["pillar"]
        a, _, _ = rd.sample("pillar", spec, rd.case_rng(3, "pillar", 1))
        b, _, _ = rd.sample("pillar", spec, rd.case_rng(3, "pillar", 1))
        c, _, _ = rd.sample("pillar", spec, rd.case_rng(3, "pillar", 2))
        self.assertEqual(a, b)
        self.assertNotEqual(a.target, c.target)

    def test_shift_moves_the_scene_and_jitter_only_the_target(self):
        spec = config()["templates"]["pillar"]
        case, shift, jitter = rd.sample("pillar", spec, rd.case_rng(3, "pillar", 0))
        base = CASES["pillar"]
        np.testing.assert_allclose(np.asarray(case.obstacles[0][1]["center"]),
                                   np.asarray(base.obstacles[0][1]["center"]) + shift)
        np.testing.assert_allclose(case.target, np.asarray(base.target) + shift + jitter)
        self.assertTrue(np.all(np.abs(jitter) <= [.05, .05, .1]))
        self.assertEqual(case.template, "pillar")
        self.assertEqual(case.obstacles[0][1]["radius"], base.obstacles[0][1]["radius"])


class DatasetFile(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "dataset.json"
        self.identity = rd.robot_identity()
        case = CASES["shelf_slot"]
        entry = dict(id="shelf_slot-000", template="shelf_slot", start=case.start, target=list(case.target),
                     obstacles=[dict(kind=kind, **{k: rd._plain(v) for k, v in kw.items()})
                                for kind, kw in case.obstacles],
                     reachable=True, note=case.note, witness=None)
        self.dataset = dict(header=dict(format=1, robot=self.identity, statistics={}), cases=[entry])

    def tearDown(self):
        self.directory.cleanup()

    def test_cases_round_trip(self):
        rd.save(self.dataset, self.path)
        case = rd.load_cases(self.path)["shelf_slot-000"]
        original = CASES["shelf_slot"]
        self.assertEqual(case.target, original.target)
        for (kind, kwargs), (kind0, kwargs0) in zip(case.obstacles, original.obstacles):
            self.assertEqual(kind, kind0)
            np.testing.assert_allclose(kwargs["center"], kwargs0["center"])
            np.testing.assert_allclose(kwargs["size"], kwargs0["size"])

    def test_another_robot_is_refused(self):
        for key, value in (("sha256", "0"*64), ("nq", 0), ("joints", {"a": 0})):
            with self.subTest(key=key):
                dataset = copy.deepcopy(self.dataset)
                dataset["header"]["robot"][key] = value
                rd.save(dataset, self.path)
                with self.assertRaisesRegex(ValueError, "another robot"):
                    rd.load_cases(self.path)

    def test_another_format_and_duplicate_ids_are_refused(self):
        dataset = copy.deepcopy(self.dataset)
        dataset["header"]["format"] = 2
        rd.save(dataset, self.path)
        with self.assertRaisesRegex(ValueError, "format"):
            rd.load_cases(self.path)
        dataset = copy.deepcopy(self.dataset)
        dataset["cases"].append(dataset["cases"][0])
        rd.save(dataset, self.path)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            rd.load_cases(self.path)


class Generation(unittest.TestCase):
    """End to end, in a subprocess (it creates its own Kokkos runtimes)."""

    def generate(self, output):
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [str(SCRIPT.parents[3])] + ([os.environ["PYTHONPATH"]] if "PYTHONPATH" in os.environ else [])))
        subprocess.run([sys.executable, str(SCRIPT), "generate", "--count", "1", "--templates", "pillar",
                        "free_near", "--jobs", "2", "--output", str(output)],
                       check=True, capture_output=True, env=environment, timeout=600)
        return json.loads(Path(output).read_text())

    def test_witnesses_are_feasible_and_generation_is_deterministic(self):
        from horizon.examples.native.reaching_scene import (make_scene, pose_metrics, start_configuration,
                                                            target_vector, tool_errors)
        from horizon.examples.native.single_node_ik import feasible
        from horizon.robot import NativeRobot
        with tempfile.TemporaryDirectory() as directory:
            first = self.generate(Path(directory) / "a.json")
            second = self.generate(Path(directory) / "b.json")
            path = Path(directory) / "a.json"
            cases = rd.load_cases(path)
        strip = lambda d: [{k: v for k, v in c.items() if k != "seconds"} for c in d["cases"]]
        self.assertEqual(strip(first), strip(second))
        statistics = first["header"]["statistics"]
        self.assertEqual(sum(s["candidates"] for s in statistics.values()), 2)
        robot = NativeRobot(rd.URDF)
        for entry in first["cases"]:
            with self.subTest(case=entry["id"]):
                case = cases[entry["id"]]
                q = np.asarray(entry["witness"]["q"])
                self.assertEqual(q.size, robot.nq)
                q0 = start_configuration(robot, case.start)
                metrics = pose_metrics(robot, make_scene(robot, case, q0), q)
                tool = np.asarray(robot.framePositions(["dagana_1_base"], q)).ravel()
                metrics["tool_error"] = float(np.linalg.norm(tool - case.target))
                self.assertTrue(feasible(case, metrics), metrics)
                # the 6D target: the witness's tool orientation, a unit quaternion
                self.assertAlmostEqual(np.linalg.norm(case.orientation), 1., places=12)
                position, angle = tool_errors(robot, q, target_vector(case, pose=True))
                self.assertLess(angle, 1e-9)
                self.assertAlmostEqual(position, metrics["tool_error"], places=12)


if __name__ == "__main__":
    unittest.main()
