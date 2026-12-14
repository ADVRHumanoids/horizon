"""Results and videos of the reaching benchmark on a dataset, for a web page.

Collects the results of one-shot IK (qp_comparison.py --json) and of
trajectory optimization (reaching_benchmark.py --json, --save for the
trajectories), for position and/or pose targets, into one JSON file: per
method the solve times and iteration counts of the solved cases (the share
solved within a time or an iteration count), and solved counts per template.
It also plots those curves (PNG) and renders showcase videos:

  one-shot IK   the accepted iterates of every attempt (start pose, then the
                random restarts), hard formulation + DAQP: iterates, not a motion
  trajectory    the optimized motion (iLQR, saved by reaching_benchmark.py
                --save), played at real time along q+ = q (+) dt v

  python reaching_report.py --dataset data/reaching_v1.json --out report \\
      --ik position=ik_position.json --ik pose=ik_pose.json \\
      --to position=to_position.json --to pose=to_pose.json \\
      --trajectories position=to_position_runs --trajectories pose=to_pose_runs \\
      --videos pillar-003 shelf_slot-012 --video-target pose
"""
import argparse
import json
from pathlib import Path

import numpy as np

from horizon.examples.native.qp_comparison import plot_solved


def _pairs(values, many=False):
    """["position=a.json", ...] -> {"position": Path("a.json"), ...}; with
    many, {"position": [Path("a.json"), ...]} (several files per target)."""
    result = {}
    for value in values or []:
        target, _, path = value.partition("=")
        if target not in ("position", "pose") or not path:
            raise SystemExit(f"expected position=PATH or pose=PATH, got {value!r}")
        if many:
            result.setdefault(target, []).append(Path(path))
        else:
            result[target] = Path(path)
    return result


def collect(ik, to, drop=()):
    """Runs as [{method, family, target, n, times, iterations, templates}],
    without the methods in drop (e.g. "IK hard+osqp")."""
    runs = []
    for family, files, key in (("IK", ik, "config"), ("TO", to, "solver")):
        for target, paths in files.items():
            results = [r for path in paths for r in json.loads(Path(path).read_text())]
            for method in dict.fromkeys(r[key] for r in results):
                if f"{family} {method}" in drop:
                    continue
                rows = [r for r in results if r[key] == method]
                solved = [r for r in rows if r.get("success")]
                templates = {}
                for r in rows:
                    t = templates.setdefault(r.get("template", r["case"]), [0, 0])
                    t[0] += bool(r.get("success"))
                    t[1] += 1
                runs.append(dict(method=f"{family} {method}", family=family, target=target, n=len(rows),
                                 solved=len(solved),
                                 times=sorted(float(r["time"]) for r in solved),
                                 iterations=sorted(int(r["iterations"]) for r in solved),
                                 templates=templates,
                                 cases={r["case"]: bool(r.get("success")) for r in rows}))
    return runs


def plot(runs, path, title):
    """The solved-share curves of every run, one figure per target kind."""
    outputs = []
    for target in dict.fromkeys(r["target"] for r in runs):
        by_method = {r["method"]: [dict(success=True, time=t, iterations=i)
                                   for t, i in zip(r["times"], r["iterations"])]
                     + [dict(success=False)]*(r["n"] - r["solved"])
                     for r in runs if r["target"] == target}
        output = Path(path).with_name(f"{Path(path).stem}_{target}{Path(path).suffix}")
        plot_solved(by_method, output, f"{title}: {target} targets")
        outputs.append(output)
    return outputs


def provenance(dataset):
    """Dataset, generator commit, this commit, CPU and date, as a sentence."""
    import datetime
    import platform
    import subprocess
    header = json.loads(Path(dataset).read_text())["header"]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = "?"
    cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")),
               platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    return (f"Dataset {Path(dataset).name} (generator seed {header['generator'].get('seed')}, commit "
            f"{header['generator'].get('commit')}); solvers at commit {commit} with local changes; {cpu}; "
            f"report made {datetime.date.today().isoformat()}.")


# ---------------------------------------------------------------- videos ---
def ik_frames(renderer, case, pose, label, restarts=20, seed=0, hold=None):
    """Frames of the IK iterates of every attempt (hard + DAQP)."""
    from horizon.examples.native.reaching_scene import target_vector
    from horizon.examples.native.single_node_ik import SingleNodeIK
    ik = SingleNodeIK(case, iterations=100, options={"ilqr.initial_state_qp": "daqp"}, formulation="hard",
                      pose=pose)
    q0 = ik.scene["q0"]
    _, best, _, attempts = ik.solve_with_restarts(q0, target_vector(case, pose), restarts,
                                                  np.random.default_rng(seed), record=True)
    frames, path = [], []
    history = best["history"]
    if hold is None:  # frames per iterate: about 30 s at 30 fps, at most 4
        hold = int(np.clip(900//max(1, sum(len(h["iterates"]) for h in history)), 1, 4))
    for a, attempt in enumerate(history):
        path = [renderer.tool(q) for q in attempt["iterates"]]
        renderer.set_path(path, (150, 150, 150) if not attempt["result"]["success"] else (37, 125, 224))
        for i, q in enumerate(attempt["iterates"]):
            last = i == len(attempt["iterates"]) - 1
            state = ("feasible" if attempt["result"]["success"] else "not feasible") if last else ""
            text = f"{label}\nattempt {a+1}/{len(history)}, iterate {i}/{len(attempt['iterates'])-1} {state}"
            frames += [renderer.frame(q, text)]*(hold*(6 if last else 1))
    return frames, dict(attempts=attempts, success=bool(best["success"]),
                        iterations=sum(len(h["iterates"]) - 1 for h in history))


def to_frames(renderer, npz, label, horizon=3., fps=30, hold=30):
    """Frames of the optimized motion at real time."""
    data = np.load(npz)
    qs, vs = data["q"], data["v"]
    robot = renderer.robot
    n = qs.shape[1] - 1
    dt = horizon/n
    times = np.arange(0, horizon, 1/fps)
    path = [renderer.tool(qs[:, k]) for k in range(n + 1)]
    renderer.set_path(path)
    frames = []
    for t in times:
        k = min(int(t/dt), n - 1)
        q = np.asarray(robot.integrate(qs[:, k], (t - k*dt)*vs[:, k])).ravel()
        frames.append(renderer.frame(q, f"{label}\nt = {t:.2f} s"))
    frames += [renderer.frame(qs[:, -1], f"{label}\nt = {horizon:.2f} s (end)")]*hold
    return frames


def videos(dataset, cases, target, trajectories, out, to_solver="ilqr"):
    from horizon.examples.native.reaching_dataset import load_cases
    from horizon.examples.native.reaching_scene import target_vector
    from horizon.examples.native.render_motion import SceneRenderer, write_video
    from horizon.solvers import pyilqr
    pose = target == "pose"
    all_cases = load_cases(dataset)
    runtime = pyilqr.KokkosRuntime()
    made = []
    try:
        for name in cases:
            case = all_cases[name]
            renderer = SceneRenderer(case, target=target_vector(case, pose))
            frames, info = ik_frames(renderer, case, pose, f"{name}: one-shot IK, hard + DAQP ({target})")
            write_video(frames, out / f"{name}_{target}_ik.mp4")
            entry = dict(case=name, template=case.template, target=target, note=case.note,
                         ik=f"{name}_{target}_ik.mp4", ik_info=info, to_solver=to_solver)
            npz = Path(trajectories) / f"{name}__{to_solver}.npz" if trajectories else None
            if npz is not None and npz.exists():
                frames = to_frames(renderer, npz, f"{name}: trajectory optimization, {to_solver} ({target})")
                write_video(frames, out / f"{name}_{target}_to.mp4")
                entry["to"] = f"{name}_{target}_to.mp4"
                saved = json.loads(npz.with_suffix(".json").read_text())
                entry["to_info"] = {k: saved.get(k) for k in ("success", "iterations", "time", "tool_error",
                                                               "orientation_error")}
            made.append(entry)
            print(f"videos: {name} ({target})", flush=True)
            del renderer
    finally:
        import gc
        gc.collect()
        del runtime
    return made


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ik", action="append", help="target=results of qp_comparison.py --json")
    parser.add_argument("--to", action="append", help="target=results of reaching_benchmark.py --json")
    parser.add_argument("--trajectories", action="append", help="target=directory of reaching_benchmark.py --save")
    parser.add_argument("--videos", nargs="*", default=[], help="case ids to render")
    parser.add_argument("--video-target", choices=("position", "pose"), default="position")
    parser.add_argument("--video-solver", default="ilqr", help="the trajectory solver whose motions are rendered")
    parser.add_argument("--drop", nargs="*", default=[], help='methods to leave out, e.g. "IK hard+osqp"')
    parser.add_argument("--timing-note", default="", help="a sentence on how the timings were taken")
    parser.add_argument("--headline", default="", help="the page's title: its finding")
    parser.add_argument("--lede", default="", help="the paragraph under the title")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = collect(_pairs(args.ik, many=True), _pairs(args.to, many=True), set(args.drop))
    name = Path(args.dataset).name
    figures = plot(runs, args.out / "solved.png", f"Reaching, {name}")
    made = []
    if args.videos:
        made = videos(args.dataset, args.videos, args.video_target,
                      _pairs(args.trajectories).get(args.video_target), args.out, args.video_solver)
    import shutil
    shutil.copy(Path(__file__).with_name("reaching_report.html"), args.out / "index.html")
    (args.out / "report.json").write_text(json.dumps(dict(dataset=name, runs=runs, videos=made,
                                                          timing=args.timing_note, provenance=provenance(args.dataset),
                                                          headline=args.headline, lede=args.lede)))
    print(f"report: {args.out / 'report.json'}; figures: {', '.join(str(f) for f in figures)}")


if __name__ == "__main__":
    main()
