"""Plain-text summaries of a problem and of the decisions a solver adds.

Everything that changes the optimum is listed: variables and their bounds,
the dynamics, each cost, residual and constraint with its node set and the
cost convention it follows, and (for a solver) the options that act as
modelling decisions.
"""
import numpy as np

from horizon.functions import Constraint, Cost, Residual, RecedingResidual, RecedingCost


def node_ranges(nodes):
    """[0, 1, 2, 5, 7, 8] -> '0-2, 5, 7-8'."""
    nodes = sorted(int(k) for k in nodes)
    if not nodes:
        return "none"
    parts, start, previous = [], nodes[0], nodes[0]
    for k in nodes[1:] + [None]:
        if k is not None and k == previous + 1:
            previous = k
            continue
        parts.append(f"{start}" if start == previous else f"{start}-{previous}")
        if k is not None:
            start = previous = k
    return ", ".join(parts)


def _bounds(variable):
    try:
        lb = np.atleast_2d(np.asarray(variable.getLowerBounds(), dtype=float))
        ub = np.atleast_2d(np.asarray(variable.getUpperBounds(), dtype=float))
    except Exception:  # parameters and views have no bounds
        return ""
    finite = np.isfinite(lb) | np.isfinite(ub)
    if not finite.any():
        return "unbounded"
    fixed = [k for k in range(lb.shape[1]) if np.all(lb[:, k] == ub[:, k])]
    bounded = [k for k in range(lb.shape[1]) if finite[:, k].any() and k not in fixed]
    text = []
    if bounded:
        text.append(f"bounded at nodes {node_ranges(bounded)}")
    if fixed:
        text.append(f"fixed at nodes {node_ranges(fixed)}")
    return "; ".join(text)


def problem_lines(problem):
    n = problem.getNNodes() - 1
    lines = [f"Problem: {n} intervals ({n + 1} nodes), dt = {problem.getDt()}"]
    state = [v.getName() for v in problem.getState().var_list]
    lines.append("Variables")
    for kind, aggregate in (("state", problem.getState()), ("input", problem.getInput())):
        for v in aggregate.var_list:
            lines.append(f"  {kind:6s} {v.getName()} [{v.getDim()}]: {_bounds(v)}")
    for name, p in problem.getParameters().items():
        lines.append(f"  param  {name} [{p.getDim()}]")
    if getattr(problem, "_discrete_dynamics", None) is not None:
        dynamics = "discrete (x+ given)"
    else:
        try:
            problem.getDynamics()
            dynamics = "continuous (xdot, integrated)"
        except ValueError:
            dynamics = "not set"
    lines.append(f"Dynamics: {dynamics} on {', '.join(state) or 'no state'}; "
                 f"initial state {'fixed' if problem.getInitialState() is not None else 'free'}")
    bounds = getattr(problem, "_bound_enforcement", None)
    if bounds is not None:
        how, weight = bounds
        lines.append(f"Bounds: {how}" + (f", weight {weight:g}" if weight else ""))
    info = getattr(problem, "_term_info", {})
    lines.append("Terms (node set; convention)")
    for name, f in problem.getCosts().items():
        if name in info:
            kind = "penalty" if info[name].kind == "penalty" else info[name].kind
            lines.append(f"  {kind:10s} {name} [{f.getDim()}] at {node_ranges(f.getNodes())}; "
                         f"{info[name].describe()}")
            continue
        if isinstance(f, (Residual, RecedingResidual)):
            kind, convention = "residual", "adds sum over nodes of |r|^2"
        else:
            kind, convention = "cost", "adds sum over nodes of l"
        lines.append(f"  {kind:10s} {name} [{f.getDim()}] at {node_ranges(f.getNodes())}; {convention}")
    for name, f in problem.getConstraints().items():
        try:
            lb, ub = f.getLowerBounds(), f.getUpperBounds()
            equality = np.allclose(lb, ub)
        except Exception:
            equality = True
        kind = "equality" if equality else "inequality"
        enforce = f"; {info[name].describe()}" if name in info and not equality else ""
        lines.append(f"  {kind:10s} {name} [{f.getDim()}] at {node_ranges(f.getNodes())}{enforce}")
    for name, term in getattr(problem, "_device_terms", {}).items():
        if term.kind == "cost":
            convention = (f"integral of dt * w c, w = {term.weight:g}" if term.timing == "integral"
                          else f"w c per node, w = {term.weight:g}")
            lines.append(f"  device     {name} at {node_ranges(term.nodes)}; {convention}")
        else:
            lines.append(f"  device ineq {name} [{term.lower.size}] at {node_ranges(term.nodes)}; "
                         f"{info[name].describe()}")
    return lines


def problem_summary(problem):
    return "\n".join(problem_lines(problem))


def ilqr_summary(solver):
    """The problem, then the iLQR options that change the solution."""
    opts = solver.opts
    get = lambda key, default: opts.get(key, default)
    lines = problem_lines(solver.prb)
    preset = getattr(solver, "preset", None)
    if preset is not None:
        name, applied = preset
        lines.append(f"Preset {name}: " + ", ".join(f"{k.removeprefix('ilqr.')}={v}" for k, v in applied.items()))
    lines.append("iLQR modelling decisions")
    gn = bool(get("ilqr.enable_gn", False))
    exact = get("ilqr.exact_residual_hessian", "")
    hessian = "Gauss-Newton" if gn else "exact (sum of squares expanded)"
    if gn and exact:
        hessian += f", exact for {exact}"
    lines.append(f"  residual Hessians: {hessian}")
    step = get("ilqr.step_solver", "kkt" if get("ilqr.use_kkt_solver", 0) else "riccati")
    if getattr(solver.prb, "_bound_enforcement", None) is not None:
        how, weight = solver.prb._bound_enforcement
        bounds = {"hard": "hard boxes of the HPIPM QP",
                  "auglag": f"augmented Lagrangian (rho from {weight:g})",
                  "penalty": f"quadratic penalty, weight {weight:g}"}[how]
    elif step == "hpipm":
        bounds = "hard rows of the HPIPM QP"
    elif get("ilqr.enable_auglag", 0):
        bounds = f"augmented Lagrangian (rho from {get('ilqr.rho_base', 1.0)})"
    else:
        rho = get("ilqr.rho_base", 0.0)
        bounds = f"quadratic penalty, weight {rho}" if rho else "ignored by the step (rho_base = 0)"
    lines.append(f"  state/input bounds: {bounds}")
    lines.append(f"  step: {step}; merit weights: {get('ilqr.merit_weights', 'global')}; "
                 f"regularization: {get('ilqr.regularization', 'legacy')}")
    lines.append(f"  running costs: scaled by 1/N in the solver, compensated by the wrapper"
                 if not get("ilqr.legacy_problem_cost_scaling", False)
                 else "  running costs: scaled by 1/N (legacy_problem_cost_scaling)")
    batched = getattr(solver, "_batched_terms", None)
    if batched:
        for name, (kind, nodes) in batched.items():
            lines.append(f"  {kind} {name} at {node_ranges(nodes)} (device batch)")
    return "\n".join(lines)
