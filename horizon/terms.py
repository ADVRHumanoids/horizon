"""Weighted terms and constraints with an explicit time convention.

A running term is declared ``over`` nodes and is a time integral:

    residual:  sum_k dt_k * 1/2 w^2 |r_k|^2        cost:  sum_k dt_k * w * l_k

so the problem stays the same when the grid is refined or dt changes. A
point term is declared ``at`` nodes and is not scaled by dt:

    residual:  sum_k 1/2 w^2 |r_k|^2               cost:  sum_k w * l_k

Both lower to ordinary Problem residuals and costs (Horizon residuals add
|r|^2 per node), so every backend minimizes the same objective.

Inequalities carry how they are enforced: ``hard`` (solver rows; a solver
that cannot honour them raises), ``soft`` (elastic rows of the HPIPM step,
or a quadratic penalty on other backends), or ``penalty`` (a quadratic
penalty residual on the violation, available everywhere).
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import casadi as cs
import numpy as np

_DT_PARAMETER = "_term_dt"


@dataclass
class TermInfo:
    """What a weighted term means, for summaries and solvers."""
    kind: str            # residual, cost, constraint, inequality, penalty
    timing: str          # integral, point
    weight: object
    nodes: Tuple[int, ...]
    enforce: Optional[str] = None
    soft: Tuple[float, float] = (0., 0.)
    lower: Optional[np.ndarray] = field(default=None, repr=False)
    upper: Optional[np.ndarray] = field(default=None, repr=False)

    def describe(self):
        w = self.weight if isinstance(self.weight, (int, float)) else "param"
        if self.kind == "residual":
            return (f"integral of dt * 1/2 w^2 |r|^2, w = {w}" if self.timing == "integral"
                    else f"1/2 w^2 |r|^2 per node, w = {w}")
        if self.kind == "cost":
            return (f"integral of dt * w l, w = {w}" if self.timing == "integral"
                    else f"w l per node, w = {w}")
        if self.kind == "penalty":
            return f"penalty: {'integral of dt * ' if self.timing == 'integral' else ''}1/2 w^2 violation^2, w = {w}"
        if self.kind == "inequality" and self.enforce == "soft":
            l1, l2 = self.soft
            return f"soft: l1 {l1:g}, l2 {l2:g}{' (times dt)' if self.timing == 'integral' else ''}"
        return self.enforce or "hard"


def _info(problem):
    if not hasattr(problem, "_term_info"):
        problem._term_info = {}
    return problem._term_info


def _n(problem):
    return problem.getNNodes() - 1


def _nodes(problem, over, at, default_over=True):
    """(timing, sorted nodes) from over= / at=."""
    n = _n(problem)
    if over is not None and at is not None:
        raise ValueError("give over= (a running term, integrated in time) or at= (point nodes), not both")
    if at is not None:
        if isinstance(at, str):
            if at == "final":
                nodes = [n]
            elif at == "initial":
                nodes = [0]
            else:
                raise ValueError(f"at= takes 'initial', 'final', a node or a list of nodes, not '{at}'")
        else:
            nodes = [int(k) for k in np.atleast_1d(at)]
        timing = "point"
    else:
        if over is None:
            if not default_over:
                raise ValueError("give over= or at=")
            over = range(n)
        nodes = [int(k) for k in np.atleast_1d(list(over) if isinstance(over, range) else over)]
        if any(k >= n for k in nodes):
            raise ValueError(f"over= integrates over intervals 0-{n - 1}; the final node {n} is a point "
                             "(use at='final')")
        timing = "integral"
    if any(k < 0 or k > n for k in nodes):
        raise ValueError(f"nodes must lie in 0-{n}")
    if len(set(nodes)) != len(nodes):
        raise ValueError("repeated nodes")
    return timing, tuple(sorted(nodes))


def _dt(problem, nodes):
    """The interval duration as an expression usable inside a term."""
    dt = problem.getDt()
    if isinstance(dt, (int, float)):
        return float(dt)
    if isinstance(dt, (list, tuple)):
        values = np.asarray(dt, dtype=float)  # symbolic lists are not supported
        name = _DT_PARAMETER
        if name not in problem.getParameters():
            problem.createParameter(name, 1)
        parameter = problem.getParameters(name)
        parameter.assign(np.r_[values, values[-1]][None, :])
        return parameter
    return dt  # a Horizon parameter or variable, evaluated node by node


def _scale(problem, timing, weight, nodes, power):
    """The factor applied to a residual (power .5) or to a cost (power 1)."""
    if timing == "point":
        return weight * (np.sqrt(.5) if power == .5 else 1.)
    dt = _dt(problem, nodes)
    if power == .5:
        return weight * (np.sqrt(dt / 2.) if isinstance(dt, float) else cs.sqrt(dt / 2.))
    return weight * dt


def residual(problem, name, r, weight=1., over=None, at=None):
    """Least-squares term: 1/2 w^2 |r|^2, integrated in time (over=) or at
    points (at=). Default: over every interval."""
    timing, nodes = _nodes(problem, over, at)
    _info(problem)[name] = TermInfo("residual", timing, weight, nodes)
    return problem.createResidual(name, _scale(problem, timing, weight, nodes, .5) * r, nodes=list(nodes))


def cost(problem, name, l, weight=1., over=None, at=None):
    """Scalar term: w l, integrated in time (over=) or at points (at=)."""
    if l.shape[0] != 1 or l.shape[1] != 1:
        raise ValueError("cost() takes a scalar; use residual() for least squares")
    timing, nodes = _nodes(problem, over, at)
    _info(problem)[name] = TermInfo("cost", timing, weight, nodes)
    return problem.createCost(name, _scale(problem, timing, weight, nodes, 1) * l, nodes=list(nodes))


def _node_list(problem, nodes):
    n = _n(problem)
    if nodes is None:
        return list(range(n + 1))
    if isinstance(nodes, str):
        return {"final": [n], "initial": [0], "running": list(range(n))}[nodes]
    return [int(k) for k in np.atleast_1d(list(nodes) if isinstance(nodes, range) else nodes)]


def constraint(problem, name, g, nodes=None, target=0.):
    """Equality g = target on nodes (default all; 'final', 'initial', 'running')."""
    nodes = _node_list(problem, nodes)
    target = np.broadcast_to(np.asarray(target, float).reshape(-1, 1), (g.shape[0], 1)).ravel()
    function = problem.createConstraint(name, g, nodes=nodes)
    function.setBounds(target, target)
    _info(problem)[name] = TermInfo("constraint", "point", 1., tuple(nodes), enforce="hard")
    return function


def inequality(problem, name, g, lower=-np.inf, upper=np.inf, nodes=None, enforce="hard",
               weight=None, l1=0., over=None):
    """lower <= g <= upper on nodes (default all), or over= running nodes.

    enforce='hard': rows of the solver (iLQR needs ilqr.step_solver = hpipm,
    or node 0/1 with ilqr.initial_state_qp; IPOPT natively).
    enforce='soft': elastic rows of the HPIPM step, penalty l1 |v| + 1/2 w^2 v^2
    (v the violation) per node, or times dt_k when declared over=.
    enforce='penalty': a residual 1/2 w^2 v^2, per node or (over=) integrated,
    on every backend.
    """
    lower = np.broadcast_to(np.asarray(lower, float).reshape(-1), (g.shape[0],)).copy()
    upper = np.broadcast_to(np.asarray(upper, float).reshape(-1), (g.shape[0],)).copy()
    if np.any(lower > upper):
        raise ValueError(f"inequality '{name}': lower > upper")
    if enforce not in ("hard", "soft", "penalty"):
        raise ValueError("enforce= takes 'hard', 'soft' or 'penalty'")
    if enforce != "hard" and weight is None:
        raise ValueError(f"inequality '{name}': enforce='{enforce}' needs weight=")
    if over is not None:
        if nodes is not None:
            raise ValueError("give nodes= (per node) or over= (integrated in time), not both")
        timing, node_list = _nodes(problem, over, None)
        node_list = list(node_list)
    else:
        timing, node_list = "point", _node_list(problem, nodes)
    if enforce == "penalty":
        rows = [cs.fmax(0, lower[i] - g[i]) for i in range(g.shape[0]) if np.isfinite(lower[i])]
        rows += [cs.fmax(0, g[i] - upper[i]) for i in range(g.shape[0]) if np.isfinite(upper[i])]
        if l1:
            raise ValueError("enforce='penalty' is quadratic; l1 needs enforce='soft'")
        violation = cs.vertcat(*rows)
        function = problem.createResidual(name, _scale(problem, timing, weight, tuple(node_list), .5) * violation,
                                          nodes=node_list)
        _info(problem)[name] = TermInfo("penalty", timing, weight, tuple(node_list), enforce,
                                        lower=lower, upper=upper)
        return function
    function = problem.createConstraint(name, g, nodes=node_list)
    function.setBounds(lower, upper)
    soft = (0., 0.)
    if enforce == "soft":
        soft = (float(l1), float(weight) ** 2)
    _info(problem)[name] = TermInfo("inequality", timing, weight, tuple(node_list), enforce, soft,
                                    lower, upper)
    return function


def enforce_bounds(problem, how="hard", weight=None):
    """How state and input bounds act: 'hard' (box rows: IPOPT, or iLQR with
    ilqr.step_solver = hpipm), 'auglag' (iLQR's augmented Lagrangian, penalty
    weight from ilqr.rho_base = weight; IPOPT: hard) or 'penalty' (iLQR's
    quadratic bound penalty of that weight; IPOPT enforces bounds exactly)."""
    if how not in ("hard", "auglag", "penalty"):
        raise ValueError("enforce_bounds() takes 'hard', 'auglag' or 'penalty'")
    if how != "hard" and not weight:
        raise ValueError(f"enforce_bounds('{how}') needs weight=")
    problem._bound_enforcement = (how, weight)


def _has_inequality_bounds(problem):
    for aggregate in (problem.getState(), problem.getInput()):
        for v in aggregate.var_list:
            lb = np.asarray(v.getLowerBounds(), float)
            ub = np.asarray(v.getUpperBounds(), float)
            if ((lb < ub) & (np.isfinite(lb) | np.isfinite(ub))).any():
                return True
    return False


def ilqr_options(problem, opts):
    """Check the problem's enforcement choices against iLQR options and
    return the options they imply (raises when iLQR cannot honour them)."""
    opts = dict(opts)
    hpipm = opts.get("ilqr.step_solver") == "hpipm"
    rows = hpipm or bool(opts.get("ilqr.initial_state_qp"))
    bounds = getattr(problem, "_bound_enforcement", None)
    if bounds is not None and _has_inequality_bounds(problem):
        how, weight = bounds
        if how == "hard" and not hpipm:
            raise ValueError("state/input bounds are enforce_bounds('hard'), which iLQR honours only with "
                             "ilqr.step_solver = 'hpipm'; or use enforce_bounds('penalty', weight=...)")
        if how != "hard":
            if hpipm:
                raise ValueError(f"enforce_bounds('{how}') with ilqr.step_solver = 'hpipm': the QP would "
                                 "enforce the bounds as hard boxes; use enforce_bounds('hard')")
            if "ilqr.rho_base" in opts and opts["ilqr.rho_base"] != weight:
                raise ValueError(f"enforce_bounds('{how}', weight) and ilqr.rho_base disagree")
            if "ilqr.enable_auglag" in opts and bool(opts["ilqr.enable_auglag"]) != (how == "auglag"):
                raise ValueError(f"enforce_bounds('{how}') and ilqr.enable_auglag disagree")
            opts["ilqr.rho_base"] = float(weight)
            opts["ilqr.enable_auglag"] = how == "auglag"
    for name, term in _device_terms(problem).items():
        if term.kind == "inequality" and not hpipm:
            raise ValueError(f"device inequality '{name}' needs ilqr.step_solver = 'hpipm'")
    for name, info in _info(problem).items():
        if info.kind != "inequality" or name not in problem.getConstraints():
            continue
        if info.enforce == "soft" and not hpipm:
            raise ValueError(f"inequality '{name}' is enforce='soft', which iLQR honours with "
                             "ilqr.step_solver = 'hpipm'; or use enforce='penalty'")
        if info.enforce == "hard" and not rows:
            raise ValueError(f"inequality '{name}' is enforce='hard', which iLQR honours with "
                             "ilqr.step_solver = 'hpipm' (any nodes) or ilqr.initial_state_qp "
                             "(node 0 or 1); or use enforce='soft' / 'penalty'")
    return opts


def soft_weights(problem):
    """{name: (l1, l2)} of the soft inequalities, times dt on running nodes."""
    result = {}
    for name, info in _info(problem).items():
        if info.kind != "inequality" or info.enforce != "soft":
            continue
        l1, l2 = info.soft
        if info.timing == "integral":
            dt = problem.getDt()
            if not isinstance(dt, (int, float)):
                raise ValueError(f"soft inequality '{name}' over running nodes needs a constant dt")
            l1, l2 = l1 * dt, l2 * dt
        result[name] = (l1, l2)
    return result


# Device (Kokkos) terms ----------------------------------------------------

@dataclass
class DeviceTerm:
    kind: str                # cost, inequality
    function: object         # DeviceCollisionCost / DeviceCollisionConstraint
    robot: object
    nodes: Tuple[int, ...]
    timing: str
    weight: float = 1.
    lower: Optional[np.ndarray] = field(default=None, repr=False)


def _device_terms(problem):
    if not hasattr(problem, "_device_terms"):
        problem._device_terms = {}
    return problem._device_terms


def _check_configuration(problem, q, name):
    first = problem.getState().var_list[0]
    if first.getName() != q.getName():
        raise ValueError(f"device term '{name}': it reads the configuration from the start of the "
                         f"state, so '{q.getName()}' must be the first state variable")


def device_cost(problem, name, cost, *, robot, q, weight=1., over=None, at=None):
    """A device cost c(q) (e.g. robot.raw.deviceCollisionCost(...)), whose
    own weight stays inside c: over= intervals adds sum dt_k w c(q_k), at=
    nodes adds w c(q_k). iLQR evaluates it natively; IPOPT through a callback.
    Build the cost with state_size = the problem's state size."""
    _check_configuration(problem, q, name)
    if name in problem.getCosts() or name in _device_terms(problem):
        raise ValueError(f"a term named '{name}' exists")
    timing, nodes = _nodes(problem, over, at)
    _device_terms(problem)[name] = DeviceTerm("cost", cost, robot, nodes, timing, float(weight))


def device_inequality(problem, name, rows, lower, *, robot, q, nodes=None, over=None, enforce="hard",
                      weight=None, l1=0.):
    """Device rows g(q) >= lower (e.g. robot.raw.deviceCollisionConstraint(...)):
    rows of iLQR's HPIPM step, hard or soft (as inequality()). Not on IPOPT yet."""
    _check_configuration(problem, q, name)
    if enforce not in ("hard", "soft"):
        raise ValueError("device inequalities are enforce='hard' or 'soft'")
    if enforce == "soft" and weight is None:
        raise ValueError(f"device inequality '{name}': enforce='soft' needs weight=")
    if over is not None:
        if nodes is not None:
            raise ValueError("give nodes= (per node) or over= (integrated in time), not both")
        timing, node_list = _nodes(problem, over, None)
    else:
        timing, node_list = "point", tuple(_node_list(problem, nodes))
    lower = np.broadcast_to(np.asarray(lower, float).reshape(-1), (rows.rows,)).copy()
    _device_terms(problem)[name] = DeviceTerm("inequality", rows, robot, node_list, timing, lower=lower)
    _info(problem)[name] = TermInfo("inequality", timing, weight, node_list, enforce,
                                    (float(l1), float(weight) ** 2) if enforce == "soft" else (0., 0.),
                                    lower, np.full(rows.rows, np.inf))


def _node_weights(problem, term):
    """The factor of each node of a device cost, over nodes 0..N."""
    n = _n(problem)
    weights = np.zeros(n + 1)
    if term.timing == "point":
        weights[list(term.nodes)] = term.weight
        return weights
    dt = problem.getDt()
    if isinstance(dt, (int, float)):
        dt = np.full(n, float(dt))
    elif isinstance(dt, (list, tuple)):
        dt = np.asarray(dt, float)
    else:
        raise ValueError("device costs integrated over= need a numeric dt (a number or a list)")
    weights[list(term.nodes)] = term.weight * dt[list(term.nodes)]
    return weights


def attach_ilqr(problem, solver):
    """Register the device terms with an iLQR solver (before softness)."""
    n = _n(problem)
    internal = np.r_[np.full(n, 1. / n), 1.]  # the solver's running/terminal normalization
    for name, term in _device_terms(problem).items():
        if term.kind == "cost":
            solver.ilqr.setBatchedCost(list(term.nodes), name, term.function,
                                       list(_node_weights(problem, term) / internal))
        else:
            solver.ilqr.setBatchedInequality(list(term.nodes), name, term.function, term.lower,
                                             np.full(term.lower.size, np.inf))


def ipopt_costs(problem):
    """NLP-level scalar costs of the device costs, and the callbacks to keep alive."""
    from horizon.device_terms import DeviceCostCallback
    costs, callbacks = [], []
    for name, term in _device_terms(problem).items():
        if term.kind != "cost":
            continue
        q = problem.getState().var_list[0]
        weights = _node_weights(problem, term)[list(term.nodes)]
        callback = DeviceCostCallback(term.function, term.robot, name, weights)
        callbacks.append(callback)
        costs.append(callback.function(cs.vec(q.getImpl(list(term.nodes)))))
    return costs, callbacks


def ipopt_check(problem):
    """IPOPT enforces bounds and inequalities exactly: refuse choices it
    cannot honour."""
    bounds = getattr(problem, "_bound_enforcement", None)
    if bounds is not None and bounds[0] == "penalty" and _has_inequality_bounds(problem):
        raise ValueError("IPOPT enforces state/input bounds exactly; use enforce_bounds('hard')")
    for name, term in _device_terms(problem).items():
        if term.kind == "inequality":
            raise ValueError(f"device inequality '{name}': IPOPT does not take device rows yet "
                             "(use iLQR with ilqr.step_solver = 'hpipm')")
    for name, info in _info(problem).items():
        if info.kind == "inequality" and info.enforce == "soft":
            raise ValueError(f"inequality '{name}': enforce='soft' needs the iLQR HPIPM step; "
                             "with IPOPT use 'hard' or 'penalty'")
