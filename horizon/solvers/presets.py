"""Named option sets, applied under the options a script passes.

Presets hold numerical settings only (tolerances, Hessian approximation,
line search, step solver). How bounds and inequalities are enforced is a
modelling decision and lives on the Problem (enforce_bounds, inequality),
not here. ``solver.summary()`` names the preset and the options it set.
"""

_COMMON = {
    "ilqr.enable_gn": True,
    "ilqr.merit_der_threshold": 1e-7,
    "ilqr.constraint_violation_threshold": 1e-7,
    "ilqr.defect_norm_threshold": 1e-7,
    "ilqr.huu_reg": 0.0,
    "ilqr.hxx_reg_growth_factor": 10.0,
    "ilqr.merit_weights": "node",
    # Kyon reaching benchmark (398 cases x 4 step variants): same solved
    # counts as legacy, 20-35% less total time, mostly from the slow tail.
    "ilqr.regularization": "adaptive",
    "ilqr.constr_decomp_type": "qr",
}

PRESETS = {
    "ilqr": {
        # Solve to convergence: Gauss-Newton, per-node merit weights.
        "offline": dict(_COMMON),
        # Same, with the structured HPIPM QP step (hard and soft inequality rows).
        "hpipm": {**_COMMON, "ilqr.step_solver": "hpipm"},
        # One iteration per control tick, warm started, with a regularized start.
        "realtime": {**_COMMON, "ilqr.rti": True, "ilqr.hxx_reg": 10.0},
    },
    "ipopt": {
        "offline": {"ipopt.tol": 1e-6, "ipopt.print_level": 0, "print_time": 0},
    },
}


def apply_preset(solver_type, name, opts):
    """The preset's options, overridden by opts; records what it set."""
    presets = PRESETS.get(solver_type, {})
    if name not in presets:
        raise ValueError(f"no preset '{name}' for {solver_type}; available: {', '.join(presets) or 'none'}")
    merged = {**presets[name], **opts}
    merged["_preset"] = (name, {k: v for k, v in presets[name].items() if k not in opts})
    return merged
