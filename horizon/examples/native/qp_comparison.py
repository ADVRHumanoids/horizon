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

--dataset runs the cases of a generated dataset (reaching_dataset.py) and
summarizes them per template; --plot draws, for the offline runs, the share
of cases solved within a given solve time and within a given number of
iterations (both summed over the attempts of a case):

  python qp_comparison.py --modes offline --dataset data/reaching_v1.json \
      --configs penalty soft+daqp hard+daqp hard+proxqp hard+osqp --plot solved.png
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
        command += ["--dataset", args.dataset] if args.dataset else []
        command += ["--pose"] if args.pose else []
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


def template_table(mode, by_config):
    """Solved cases per template (rows) and configuration (columns)."""
    names = list(by_config)
    templates = list(dict.fromkeys(r.get("template", r["case"]) for r in next(iter(by_config.values()))))
    lines = [f"{'template':<14}" + "".join(f"{n:>14}" for n in names)]
    for template in templates + ["all"]:
        cells = []
        for n in names:
            rows = [r for r in by_config[n] if template == "all" or r.get("template", r["case"]) == template]
            cells.append(f"{sum(bool(r.get('success')) for r in rows)}/{len(rows)}")
        lines.append(f"{template:<14}" + "".join(f"{c:>14}" for c in cells))
    return "\n".join(lines)


# Categorical slots of the dataviz reference palette (validated: CVD and
# normal-vision separation pass; below 3:1 contrast on white, so every line
# is also labelled at its end).
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, TEXT_SECONDARY, GRID = "#0b0b0b", "#6b6b6b", "#e7e7e7"


def plot_solved(by_config, path, title):
    """Share of cases solved within a solve time / a number of iterations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, constrained_layout=True)
    measures = (("time", 1e3, "solve time per case [ms], summed over restarts"),
                ("iterations", 1, "iterations per case, summed over restarts"))
    for ax, (key, scale, label) in zip(axes, measures):
        everything = [scale*r[key] for results in by_config.values() for r in results if r.get("success")]
        low, high = min(everything), max(everything)
        ends = []
        for color, (name, results) in zip(SERIES_COLORS, by_config.items()):
            values = np.sort([scale*r[key] for r in results if r.get("success")])
            share = 100*np.arange(1, len(values) + 1)/len(results)
            # a step function from the left edge to the right edge of the panel
            x = np.r_[low, values, high*1.6]
            y = np.r_[0., share, share[-1] if len(share) else 0.]
            ax.step(x, y, where="post", color=color, linewidth=2, label=name)
            ends.append((y[-1], name, color))
        # end labels, moved apart vertically where the curves end together
        gap, placed = 6., []
        for end, name, color in sorted(ends, reverse=True):
            placed.append((min(end, placed[-1][0] - gap) if placed else end, end, name, color))
        shift = max(0., -min(p[0] for p in placed)) if placed else 0.
        for at, end, name, color in placed:
            ax.annotate(f"{name} {end:.0f}%", (high*1.6, end), xytext=(high*2.4, at + shift),
                        textcoords="data", va="center", fontsize=8, color=TEXT, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=color, linewidth=1, shrinkA=0, shrinkB=0,
                                            relpos=(0., .5)))
        ax.set_xscale("log")
        ax.set_xlim(low/1.2, high*1.6)
        ax.set_xlabel(label, color=TEXT)
        ax.grid(True, which="major", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_SECONDARY)
        ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)
    axes[0].set_ylabel("cases solved [%]", color=TEXT)
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    figure.suptitle(title, color=TEXT)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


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
    parser.add_argument("--dataset", help="cases of a generated dataset instead of the curated ones")
    parser.add_argument("--pose", action="store_true", help="6D targets (cases of a --dataset)")
    parser.add_argument("--configs", nargs="+", help="only these configurations (e.g. penalty hard+daqp)")
    parser.add_argument("--plot", help="offline: plot the share of cases solved vs time and iterations")
    args = parser.parse_args()

    selected = [c for c in configurations(args.backends) if not args.configs or c[0] in args.configs]
    if args.configs and len(selected) != len(args.configs):
        parser.error(f"unknown configurations in {args.configs}")
    jobs = [(mode, *config) for mode in args.modes for config in selected]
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
        print(template_table(mode, by_config) if args.dataset else table(mode, by_config))
        if args.plot and mode == "offline" and by_config:
            count = len(next(iter(by_config.values())))
            source = Path(args.dataset).name if args.dataset else "curated cases"
            plot_solved(by_config, args.plot,
                        f"Single-node IK, {count} cases ({source}), up to {args.restarts} restarts, "
                        f"{args.iterations} iterations per attempt")
            print(f"\nplot: {args.plot}")


if __name__ == "__main__":
    main()
