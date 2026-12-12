"""Compare the QP backends of iLQR's initial-state step on single-node IK.

Every configuration runs the reaching benchmark's cases through
single_node_ik.py (offline: one solve from the start pose; online: closed-loop
IK at one iteration per 20 ms tick), each configuration in its own process:

  penalty      soft collisions and CoM, joint limits as a quadratic penalty
               (no QP: the equality-constrained KKT step)
  soft+<qp>    same costs, joint limits as hard rows of the QP
  hard+<qp>    joint limits, collision clearances and the CoM margin all as
               hard QP inequalities (no collision or CoM cost)

Offline, --restarts K (default 20) retries an infeasible or missed solve from
up to K random arm configurations (single_node_ik.py --restarts); times and
iterations then add up over the attempts. --restarts 0 for single solves.

  python qp_comparison.py [--modes offline online] [--jobs 4] [--json out.json]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BACKENDS = ("osqp", "proxqp", "daqp")


def configurations(backends):
    yield "penalty", "soft", {}
    for formulation in ("soft", "hard"):
        for backend in backends:
            yield f"{formulation}+{backend}", formulation, {"ilqr.initial_state_qp": backend}


def run(mode, name, formulation, options, args):
    with tempfile.NamedTemporaryFile(suffix=".json") as output:
        command = [sys.executable, str(HERE / "single_node_ik.py"), mode, "--all",
                   "--formulation", formulation, "--opts", json.dumps(options), "--json", output.name]
        command += ["--iterations", str(args.iterations), "--repeat", str(args.repeat),
                    "--restarts", str(args.restarts), "--seed", str(args.seed)] if mode == "offline" else []
        try:
            subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
            results = json.loads(Path(output.name).read_text())
        except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError) as error:
            # A whole configuration that times out or crashes is reported, not fatal.
            print(f"{mode} {name}: no results ({type(error).__name__})", file=sys.stderr)
            return None
    for r in results:
        r.update(mode=mode, config=name)
    return results


def summary(mode, name, results):
    solved = [r for r in results if r.get("success")]
    calls = sum(r.get("qp_calls", 0) for r in results)
    line = f"{name:<14} solved {len(solved):>2}/{len(results)}"
    if mode == "offline":
        if solved:
            line += (f"   median of solved: {np.median([r['iterations'] for r in solved]):5.1f} it "
                     f"{1e3*np.median([r['time'] for r in solved]):7.1f} ms")
        else:
            line += " " * 38
    else:
        ticks = [r for r in results if "median_ms" in r]
        line += (f"   tick median {np.median([r['median_ms'] for r in ticks]):5.2f} ms, "
                 f"worst {max(r['max_ms'] for r in ticks):6.2f} ms")
    if calls:
        qp_time = sum(r["qp_time"] for r in results)
        solve_time = sum(r["time"] for r in results) if mode == "offline" else \
            sum(r["median_ms"]*r["ticks"]/1e3 for r in results if "median_ms" in r)
        line += (f"   QP: {1e6*qp_time/calls:6.1f} us/call, "
                 f"{sum(r['qp_iterations'] for r in results)/calls:6.1f} it/call, "
                 f"{100*qp_time/max(solve_time, 1e-12):4.1f}% of solve, "
                 f"{sum(r['qp_failures'] for r in results)} failed")
    return line


def table(mode, by_config):
    names = list(by_config)
    cases = [r["case"] for r in next(iter(by_config.values()))]
    lines = [f"{'case':<14}" + "".join(f"{n:>17}" for n in names)]
    for i, case in enumerate(cases):
        cells = []
        for n in names:
            r = by_config[n][i]
            if "env" not in r:
                cells.append("crash")
            elif mode == "offline":
                attempts = f"/{r['attempts']}" if r.get("attempts", 1) > 1 else ""
                cells.append(("ok " if r["success"] else "x ") + f"{r['iterations']:>3} {1e3*r['time']:5.0f}"
                             + attempts)
            else:
                cells.append(("ok " if r["success"] else "x ") + f"{100*r['tracking']:5.1f}cm")
        lines.append(f"{case:<14}" + "".join(f"{c:>17}" for c in cells))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", nargs="+", default=["offline", "online"], choices=("offline", "online"))
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=BACKENDS)
    parser.add_argument("--iterations", type=int, default=100, help="offline iteration limit")
    parser.add_argument("--repeat", type=int, default=3, help="offline: fastest of this many solves")
    parser.add_argument("--restarts", type=int, default=20, help="offline: random restarts (0: none)")
    parser.add_argument("--seed", type=int, default=0, help="offline: random seed of the restarts")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--json", help="write every result to this file")
    args = parser.parse_args()

    jobs = [(mode, *config) for mode in args.modes for config in configurations(args.backends)]
    with ThreadPoolExecutor(args.jobs) as pool:
        outputs = list(pool.map(lambda job: run(*job, args), jobs))
    everything = [r for results in outputs if results for r in results]
    if args.json:
        Path(args.json).write_text(json.dumps(everything, indent=1))
    for mode in args.modes:
        by_config = {name: results for (m, name, _, _), results in zip(jobs, outputs) if m == mode and results}
        missing = [name for (m, name, _, _), results in zip(jobs, outputs) if m == mode and not results]
        if missing:
            print(f"(no results, timed out or crashed: {', '.join(missing)})")
        print(f"\n=== {mode} " + ("(iterations and ms per case, /attempts when restarted)" if mode == "offline"
                                 else "(max tracking error per case)"))
        for name, results in by_config.items():
            print(summary(mode, name, results))
        print()
        print(table(mode, by_config))


if __name__ == "__main__":
    main()
