"""Generated reaching datasets: feasible targets and obstacles from the curated scenes.

Every case is built backwards from a solution. A template (one of the curated
cases of reaching_scene.CASES) is perturbed:

  shift    obstacles and target move together (a box in world frame)
  jitter   the target moves alone (half-widths of a box)

A sample is redrawn while the start pose is closer to the obstacles than
`start_clearance`. Then a witness is searched: the hard single-node IK with
DAQP (joint limits, self and environment clearance and the CoM margin as QP
inequalities) from the start pose, then from random arm configurations, up to
`witness.restarts` times. A case is kept only if a witness passes the
benchmark's own feasibility test (single_node_ik.feasible): the dataset
stores it, so every kept case is reachable by construction. A sample without
a witness is dropped, not labelled unreachable: failing to find a solution
proves nothing. Its clearances keep the solver's margins (3 cm environment,
2 cm self, 5 cm CoM) on top of what the feasibility test requires.

Generation is deterministic: each case draws from its own random generator,
seeded by (seed, template, index), so parallel workers and their scheduling
do not change the result.

Each kept case also stores the witness's tool orientation: with it, the case
is a 6D (pose) target that is still reachable by construction
(single_node_ik.py / reaching_benchmark.py --pose).

The dataset is one JSON file: a header (format, generator, the embedded
config, the robot's URDF hash and q layout, statistics) and the cases. A
dataset only loads for the robot it was generated for (same URDF bytes, same
q layout): the witnesses are configurations of that model.

  python reaching_dataset.py generate --config reaching_suites.yaml --output data/reaching_v1.json
  python reaching_dataset.py curated --output data/reaching_curated.json
  python reaching_dataset.py show data/reaching_v1.json
  python single_node_ik.py offline --dataset data/reaching_v1.json --all
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time
import zlib

import numpy as np

from horizon.examples.native.reaching_scene import CASES, TOOL, URDF, Case

FORMAT = 1
GENERATOR_VERSION = "1"
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "reaching_suites.yaml"


# ---------------------------------------------------------------- config ---
def load_config(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    validate_config(config)
    return config


def validate_config(config):
    """Raises ValueError on an unusable config; fills defaults in place."""
    if config.get("format") != FORMAT:
        raise ValueError(f"config format must be {FORMAT}")
    config.setdefault("seed", 0)
    config.setdefault("start_clearance", .03)
    config.setdefault("draws", 50)
    witness = config.setdefault("witness", {})
    witness.setdefault("restarts", 30)
    witness.setdefault("max_iterations", 100)
    templates = config.get("templates")
    if not templates:
        raise ValueError("config: no templates")
    for name, spec in templates.items():
        if name not in CASES:
            raise ValueError(f"template {name!r} is not a curated case ({', '.join(CASES)})")
        if not CASES[name].reachable:
            raise ValueError(f"template {name!r}: an unreachable case has no witness")
        if int(spec.get("count", 0)) < 0:
            raise ValueError(f"template {name!r}: negative count")
        lower, upper = (np.asarray(v, float) for v in spec.get("shift", [[0, 0, 0], [0, 0, 0]]))
        if lower.shape != (3,) or upper.shape != (3,) or np.any(lower > upper):
            raise ValueError(f"template {name!r}: shift must be [[3 lower], [3 upper]] with lower <= upper")
        jitter = np.asarray(spec.get("jitter", [0, 0, 0]), float)
        if jitter.shape != (3,) or np.any(jitter < 0):
            raise ValueError(f"template {name!r}: jitter must be 3 non-negative half-widths")
    return config


# -------------------------------------------------------------- sampling ---
def case_rng(seed, template, index):
    """The random generator of one case: independent of the other cases."""
    return np.random.default_rng([int(seed), zlib.crc32(template.encode()), int(index)])


def shifted_obstacles(obstacles, shift):
    moved = []
    for kind, kwargs in obstacles:
        kwargs = dict(kwargs)
        kwargs["center"] = tuple(float(c) for c in np.asarray(kwargs["center"], float) + shift)
        moved.append((kind, kwargs))
    return moved


def sample(template, spec, rng):
    """One perturbation of a template: (Case, shift, jitter)."""
    base = CASES[template]
    lower, upper = (np.asarray(v, float) for v in spec.get("shift", [[0, 0, 0], [0, 0, 0]]))
    half = np.asarray(spec.get("jitter", [0, 0, 0]), float)
    shift = rng.uniform(lower, upper)
    jitter = rng.uniform(-half, half)
    target = tuple(float(t) for t in np.asarray(base.target, float) + shift + jitter)
    case = Case(target, shifted_obstacles(base.obstacles, shift), note=f"{base.note} (generated)",
                start=spec.get("start", base.start), template=template)
    return case, shift, jitter


# --------------------------------------------------------------- workers ---
_WORKER = {}


def _worker_init():
    from horizon.solvers import pyilqr
    from horizon.robot import NativeRobot
    _WORKER["runtime"] = pyilqr.KokkosRuntime()  # one per process
    _WORKER["robot"] = NativeRobot(URDF)


def _start_clear(case, clearance):
    from horizon.examples.native.reaching_scene import make_scene, pose_metrics, start_configuration
    robot = _WORKER["robot"]
    q0 = start_configuration(robot, case.start)
    if not case.obstacles:
        return True, None
    env = pose_metrics(robot, make_scene(robot, case, q0), q0)["env"]
    return env >= clearance, env


def _witness(case, config, rng):
    """(witness record or None, seconds): hard + DAQP from the start pose, then restarts."""
    import gc
    from horizon.examples.native.single_node_ik import SingleNodeIK, feasible
    witness = config["witness"]
    started = time.perf_counter()
    ik = SingleNodeIK(case, iterations=witness["max_iterations"], options={"ilqr.initial_state_qp": "daqp"},
                      formulation="hard")
    q0, target = ik.scene["q0"], np.asarray(case.target, float)
    first = ik.solve(q0, target)
    first_result = dict(first[1], **ik.report(first[0], target))
    q, best, totals, attempts = ik.solve_with_restarts(q0, target, witness["restarts"], rng, first=first)
    pose = np.asarray(ik.robot.framePose(TOOL, q)).ravel()  # position, quaternion (x, y, z, w)
    del ik
    gc.collect()
    if not best["success"]:
        return None, time.perf_counter() - started
    record = dict(q=[float(v) for v in q], tool_error=best["tool_error"],
                  orientation=[float(v) for v in pose[3:]/np.linalg.norm(pose[3:])],
                  metrics={k: best[k] for k in ("env", "self", "com", "feet", "limits")},
                  attempts=attempts, iterations=totals["iterations"],
                  solved_from_start=bool(feasible(case, first_result)))
    return record, time.perf_counter() - started


def _generate_one(job):
    """One case: sample until the start pose is clear, then search a witness."""
    template, spec, index, config, case_id = job
    rng = case_rng(config["seed"], template, index)
    if case_id is not None:  # curated: the template itself
        case = CASES[template]
        case = Case(case.target, case.obstacles, case.reachable, case.note, case.start, template=template)
        shift = jitter = np.zeros(3)
    else:
        case_id = f"{template}-{index:03d}"
        for draw in range(config["draws"]):
            case, shift, jitter = sample(template, spec, rng)
            clear, _ = _start_clear(case, config["start_clearance"])
            if clear:
                break
        else:
            return dict(id=case_id, template=template, rejected="start pose in collision")
    entry = dict(id=case_id, template=template, start=case.start, target=list(case.target),
                 obstacles=[dict(kind=kind, **{k: _plain(v) for k, v in kwargs.items()})
                            for kind, kwargs in case.obstacles],
                 reachable=case.reachable, note=case.note,
                 sample=dict(shift=[float(v) for v in shift], jitter=[float(v) for v in jitter]))
    if not case.reachable:
        entry["witness"] = None
        return entry
    witness, seconds = _witness(case, config, rng)
    if witness is None:
        return dict(id=case_id, template=template, rejected="no witness", seconds=seconds)
    entry["witness"] = witness
    # 6D targets: the witness's tool orientation, reachable by construction
    entry["orientation"] = witness["orientation"]
    entry["seconds"] = seconds
    return entry


def _plain(value):
    return [float(v) for v in np.ravel(value)] if np.ndim(value) else float(value)


# ------------------------------------------------------------ generation ---
def robot_identity():
    from horizon.robot import NativeRobot
    robot = NativeRobot(URDF)
    return dict(urdf=str(URDF.relative_to(HERE.parents[2])), sha256=hashlib.sha256(URDF.read_bytes()).hexdigest(),
                nq=int(robot.nq), nv=int(robot.nv),
                joints={name: int(robot.raw.joint_iq(name)) for name in robot.raw.joint_names})


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def generate(config, jobs=4, curated=False, progress=True):
    """The dataset as a dict: header and cases (generated, or the curated cases)."""
    if curated:
        work = [(name, {}, 0, config, name) for name in CASES]
    else:
        work = [(name, spec, index, config, None)
                for name, spec in config["templates"].items() for index in range(int(spec.get("count", 0)))]
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")  # a fresh Kokkos runtime per worker
    cases, rejected = [], []
    with ProcessPoolExecutor(jobs, mp_context=context, initializer=_worker_init) as pool:
        for done, entry in enumerate(pool.map(_generate_one, work), 1):
            (rejected if "rejected" in entry else cases).append(entry)
            if progress:
                state = entry.get("rejected", "ok")
                print(f"[{done}/{len(work)}] {entry['id']}: {state}", file=sys.stderr, flush=True)
    statistics = {}
    for name in dict.fromkeys(w[0] for w in work):
        statistics[name] = dict(
            candidates=sum(w[0] == name for w in work),
            kept=sum(c["template"] == name for c in cases),
            start_in_collision=sum(r["template"] == name and r["rejected"].startswith("start") for r in rejected),
            no_witness=sum(r["template"] == name and r["rejected"] == "no witness" for r in rejected))
    header = dict(format=FORMAT,
                  generator=dict(script=Path(__file__).name, version=GENERATOR_VERSION, commit=_commit(),
                                 curated=curated, seed=config["seed"], config=config,
                                 seconds=round(time.perf_counter() - started, 1)),
                  robot=robot_identity(), statistics=statistics)
    return dict(header=header, cases=cases)


# ----------------------------------------------------------- save / load ---
def save(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset, indent=1) + "\n")


def case_from_entry(entry):
    obstacles = []
    for obstacle in entry["obstacles"]:
        kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in obstacle.items() if k != "kind"}
        obstacles.append((obstacle["kind"], kwargs))
    orientation = entry.get("orientation")
    return Case(tuple(entry["target"]), obstacles, entry.get("reachable", True), entry.get("note", ""),
                entry.get("start", "ready"), template=entry.get("template", ""),
                orientation=None if orientation is None else tuple(orientation))


def load_dataset(path, check_robot=True):
    """(header, entries) of a dataset; refuses another format or robot."""
    dataset = json.loads(Path(path).read_text())
    header = dataset.get("header", {})
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: dataset format {header.get('format')!r}, expected {FORMAT}")
    if check_robot:
        current, stored = robot_identity(), header.get("robot", {})
        for key in ("sha256", "nq", "nv", "joints"):
            if stored.get(key) != current[key]:
                raise ValueError(f"{path}: generated for another robot model ({key} differs): "
                                 "its witnesses are not configurations of the current one")
    ids = [entry["id"] for entry in dataset["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case ids")
    return header, dataset["cases"]


def load_cases(path, check_robot=True):
    """The dataset's cases as {id: Case}, in file order."""
    _, entries = load_dataset(path, check_robot)
    return {entry["id"]: case_from_entry(entry) for entry in entries}


def show(path):
    header, entries = load_dataset(path)
    generator = header["generator"]
    print(f"{path}: {len(entries)} cases, generator v{generator['version']} at {generator['commit']}, "
          f"seed {generator['seed']}, {generator.get('seconds', '?')} s")
    print(f"{'template':<14}{'candidates':>11}{'kept':>6}{'start hit':>10}{'no witness':>11}"
          f"{'from start':>11}{'median attempts':>16}")
    for name, s in header["statistics"].items():
        kept = [e for e in entries if e["template"] == name and e.get("witness")]
        from_start = sum(e["witness"]["solved_from_start"] for e in kept)
        attempts = np.median([e["witness"]["attempts"] for e in kept]) if kept else float("nan")
        print(f"{name:<14}{s['candidates']:>11}{s['kept']:>6}{s['start_in_collision']:>10}{s['no_witness']:>11}"
              f"{from_start:>11}{attempts:>16.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "curated"):
        command = sub.add_parser(name)
        command.add_argument("--config", default=str(DEFAULT_CONFIG))
        command.add_argument("--output", required=True)
        command.add_argument("--jobs", type=int, default=4)
        if name == "generate":
            command.add_argument("--count", type=int, help="override every template's count")
            command.add_argument("--templates", nargs="+", help="only these templates")
    sub.add_parser("show").add_argument("dataset")
    args = parser.parse_args()
    if args.command == "show":
        show(args.dataset)
        return 0
    config = load_config(args.config)
    if args.command == "generate":
        if args.templates:
            unknown = set(args.templates) - set(config["templates"])
            if unknown:
                parser.error(f"templates not in the config: {sorted(unknown)}")
            config["templates"] = {k: v for k, v in config["templates"].items() if k in args.templates}
        if args.count is not None:
            for spec in config["templates"].values():
                spec["count"] = args.count
    dataset = generate(config, args.jobs, curated=args.command == "curated")
    save(dataset, args.output)
    show(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
