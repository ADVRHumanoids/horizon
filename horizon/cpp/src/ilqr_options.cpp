#include "ilqr/options.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace horizon::ilqr
{
const std::vector<OptionInfo> &optionTable()
{
    // Keep sorted by topic. A key read by IterativeLQR but missing here is a
    // programming error: the option reader refuses it.
    static const std::vector<OptionInfo> table = {
        // iteration and output
        {"ilqr.max_iter", "int", "100",
         "Iteration limit of a solve (Python wrapper; C++ passes it to "
         "solve())."},
        {"ilqr.print_level", "int", "1",
         "Output: 0 silent, 1 status messages and (Python) one line per "
         "iteration, 2 also diagnostics (as verbose)."},
        {"ilqr.verbose", "int", "0", "Print solver diagnostics."},
        {"ilqr.log", "int", "0",
         "Print per-node backward-pass details (very verbose)."},
        {"ilqr.compatibility_diagnostics", "string", "once",
         "Report state-space compatibility fallbacks: off, once or verbose."},
        {"ilqr.n_threads", "int", "0",
         "Worker threads for per-node evaluation (0: serial)."},
        {"ilqr.rti", "int", "0",
         "Real-time iteration: every solve() is one warm-started iteration "
         "that never stops the controller."},
        // stopping
        {"ilqr.merit_der_threshold", "double", "1e-3",
         "Stop when the merit directional derivative, relative to 1 + |merit|, "
         "is below this."},
        {"ilqr.step_length_threshold", "double", "1e-9",
         "Augmented Lagrangian: treat the inner problem as stationary when the "
         "step is below this, relative to 1 + |u|."},
        {"ilqr.constraint_violation_threshold", "double", "1e-6",
         "Largest constraint violation (L1, node-averaged) at convergence."},
        {"ilqr.defect_norm_threshold", "double", "1e-6",
         "Largest dynamics defect (L1, node-averaged) at convergence."},
        // model
        {"ilqr.enable_gn", "bool", "false",
         "Gauss-Newton Hessian for residual costs (Python wrapper)."},
        {"ilqr.exact_residual_hessian", "string or bool", "",
         "Residuals (comma-separated names, or all) that keep their exact "
         "Hessian under Gauss-Newton."},
        {"ilqr.legacy_problem_cost_scaling", "bool", "false",
         "Python wrapper: register Problem costs without the 1/N running-cost "
         "compensation."},
        {"ilqr.integrator", "string", "RK4",
         "Unused (kept for old configurations)."},
        {"ilqr.closed_loop_forward_pass", "int", "1",
         "Unused (kept for old configurations)."},
        {"ilqr.codegen_enabled", "int", "0",
         "Generate and compile C code for the CasADi dynamics."},
        {"ilqr.codegen_workdir", "string", "/tmp",
         "Directory for generated code."},
        {"ilqr.sparse_dynamics", "int", "0",
         "Exploit sparse dynamics Jacobians in the backward pass."},
        // bounds
        {"ilqr.enable_auglag", "int", "0",
         "Enforce state and input bounds with an augmented Lagrangian (else a "
         "quadratic penalty of weight rho_base)."},
        {"ilqr.rho_base", "double", "1 with auglag, else 0",
         "Initial (or fixed) bound penalty weight."},
        {"ilqr.rho_growth_factor", "double", "10",
         "Augmented Lagrangian penalty growth."},
        {"ilqr.rho_max", "double", "1e8",
         "Augmented Lagrangian penalty limit."},
        {"ilqr.auglag_progress_ratio", "double", "0.5",
         "Violation decrease required to keep the penalty."},
        {"ilqr.auglag_inner_tolerance", "double", "1e-10",
         "Final inner-problem tolerance of the augmented Lagrangian."},
        {"ilqr.auglag_adaptive_tolerances", "int", "1",
         "Tighten the inner tolerances as the outer iterations progress."},
        // step computation
        {"ilqr.step_solver", "string", "riccati",
         "Step computation: riccati, kkt (sparse KKT) or hpipm (structured QP "
         "with inequality rows)."},
        {"ilqr.use_kkt_solver", "int", "0", "Same as step_solver = kkt."},
        {"ilqr.kkt_decomp_type", "string", "lu",
         "Factorization of the KKT step: ldlt, qr, lu, cod or svd."},
        {"ilqr.kkt_reg", "double", "0",
         "Regularization of the constraint block of the stage KKT systems."},
        {"ilqr.constr_decomp_type", "string", "qr",
         "Decomposition of the constraint rows in the backward pass: ldlt, "
         "qr, lu, cod or svd."},
        {"ilqr.svd_threshold", "double", "1e-6",
         "Rank threshold of the SVD and COD decompositions."},
        {"ilqr.constraint_gn_weight", "double", "0",
         "Add weight * C'C of the equality rows to the Hessian."},
        {"ilqr.constraint_gn_gradient", "int", "0",
         "Also add weight * C'h to the gradient."},
        {"ilqr.initial_state_qp", "string", "",
         "QP backend for node-0 inequalities and the first input (daqp, osqp, "
         "proxqp; empty: off)."},
        {"ilqr.initial_state_qp_tolerance", "double", "backend default",
         "Tolerance of the initial-state QP."},
        {"ilqr.initial_state_qp_max_iter", "int", "0 (backend default)",
         "Iteration limit of the initial-state QP."},
        {"ilqr.initial_state_qp_regularization", "double", "1e-9",
         "Hessian regularization of the initial-state QP."},
        // HPIPM step
        {"ilqr.hpipm.mode", "string", "balance",
         "HPIPM mode: speed_abs, speed, balance or robust."},
        {"ilqr.hpipm.tolerance", "double", "1e-8", "HPIPM tolerance."},
        {"ilqr.hpipm.max_iter", "int", "50", "HPIPM iteration limit."},
        {"ilqr.hpipm.regularization", "double", "0",
         "HPIPM primal regularization (0: HPIPM default)."},
        {"ilqr.hpipm.warm_start", "int", "0",
         "Warm-start HPIPM from the previous QP solution."},
        {"ilqr.hpipm.screening", "double", "inf",
         "Leave out inequality rows with more slack than this (inf: keep "
         "all)."},
        {"ilqr.hpipm.eliminate", "int", "1",
         "Eliminate equality rows before the QP."},
        {"ilqr.hpipm.elastic", "double", "100",
         "L1 weight of the elastic retry when the QP is infeasible (0: no "
         "retry)."},
        {"ilqr.hpipm.violation_limit", "double", "0.2",
         "Floor of the violation ceiling that trial steps must respect."},
        // globalization
        {"ilqr.globalization", "string", "legacy",
         "Only legacy (line search) remains."},
        {"ilqr.enable_line_search", "int", "1",
         "Backtracking line search on the merit function."},
        {"ilqr.line_search_accept_ratio", "double", "1e-4",
         "Armijo sufficient-decrease constant."},
        {"ilqr.alpha_min", "double", "1e-3", "Smallest step length tried."},
        {"ilqr.step_length", "double", "1", "Initial step length."},
        {"ilqr.step_check", "int", "1",
         "Without line search: reject a full step that increases the merit."},
        {"ilqr.merit_weights", "string", "global",
         "Merit penalty weights: global (largest multiplier) or node (each "
         "node's own)."},
        {"ilqr.second_order_correction", "int", "0",
         "Second-order correction of rejected full steps."},
        {"ilqr.use_filter", "int", "0",
         "Accept trials with a (cost, violation) filter instead of Armijo."},
        {"ilqr.filter_beta", "double", "0.99", "Filter violation margin."},
        {"ilqr.filter_gamma", "double", "0.2", "Filter cost margin."},
        {"ilqr.collision_step_tau", "double", "0",
         "Collision step control: largest fraction of a pair's clearance "
         "closed in one step (0: off)."},
        {"ilqr.collision_step_allowance", "double", "0.005",
         "Clearance added to each pair's distance for step control [m]."},
        {"ilqr.slope_check", "int", "0",
         "Debug: compare merit slopes with finite differences (k >= 2: also "
         "profile every k iterations)."},
        // regularization
        {"ilqr.regularization", "string", "adaptive",
         "hxx_reg update: legacy (grow on failure, shrink on alpha > 0.1) or "
         "adaptive (actual vs predicted merit reduction)."},
        {"ilqr.hxx_reg", "double", "0", "Initial state Hessian regularization."},
        {"ilqr.hxx_reg_base", "double", "0", "Smallest hxx_reg."},
        {"ilqr.hxx_reg_growth_factor", "double", "1e3",
         "Growth factor of hxx_reg."},
        {"ilqr.huu_reg", "double", "0", "Input Hessian regularization."},
    };
    return table;
}

bool isKnownOption(const std::string &key)
{
    static const auto names = []
    {
        std::unordered_set<std::string> set;
        for (const auto &option : optionTable())
        {
            set.insert(option.name);
        }
        return set;
    }();
    return names.count(key) || key.rfind(hpipmArgumentPrefix(), 0) == 0;
}

namespace
{
std::size_t editDistance(const std::string &a, const std::string &b)
{
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j)
    {
        row[j] = j;
    }
    for (std::size_t i = 1; i <= a.size(); ++i)
    {
        std::size_t diagonal = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j)
        {
            const std::size_t above = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1,
                               diagonal + (a[i - 1] != b[j - 1])});
            diagonal = above;
        }
    }
    return row[b.size()];
}
} // namespace

void checkOption(const std::string &key)
{
    if (isKnownOption(key))
    {
        return;
    }
    const OptionInfo *closest = nullptr;
    std::size_t best = std::string::npos;
    for (const auto &option : optionTable())
    {
        const auto distance = editDistance(key, option.name);
        if (distance < best)
        {
            best = distance;
            closest = &option;
        }
    }
    std::string message = "unknown iLQR option '" + key + "'";
    if (closest && best <= std::max<std::size_t>(3, key.size() / 4))
    {
        message += "; did you mean '" + closest->name + "'?";
    }
    throw std::invalid_argument(message);
}
} // namespace horizon::ilqr
