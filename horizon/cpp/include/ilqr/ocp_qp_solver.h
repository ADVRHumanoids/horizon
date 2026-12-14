#pragma once

#include <Eigen/Dense>
#include <memory>
#include <map>
#include <string>
#include <vector>

namespace horizon::ilqr
{

/**
 * One stage k = 0..N of a structured (optimal-control) QP:
 *
 *     min  sum_k 1/2 x'Q x + u'S x + 1/2 u'R u + q'x + r'u
 *              + soft-constraint slack penalties
 *     s.t. x_{k+1} = A x_k + B u_k + b          (k < N)
 *          lbx <= x[idxbx] <= ubx,  lbu <= u[idxbu] <= ubu
 *          lg  <= C x + D u <= ug
 *
 * Sizes come from the matrices: nx = Q.rows(), nu = R.rows() (0 at the last
 * stage). S is nu x nx. Bounds may be infinite on one side. A box or general
 * row with equal lower and upper bounds is an equality.
 *
 * Soft rows: `soft` lists general rows (indices into C/D) that may be
 * violated by slacks s_l, s_u >= 0, i.e. lg - s_l <= C x + D u <= ug + s_u,
 * at the cost 1/2 Zl s_l^2 + zl s_l (and likewise for the upper side): an
 * exact penalty when zl, zu exceed the multipliers.
 */
struct OcpQpStage
{
    Eigen::MatrixXd A, B;
    Eigen::VectorXd b;
    Eigen::MatrixXd Q, S, R;
    Eigen::VectorXd q, r;
    std::vector<int> idxbx, idxbu;
    Eigen::VectorXd lbx, ubx, lbu, ubu;
    Eigen::MatrixXd C, D;
    Eigen::VectorXd lg, ug;
    std::vector<int> soft;
    Eigen::VectorXd Zl, Zu, zl, zu;

    int nx() const
    {
        return static_cast<int>(Q.rows());
    }
    int nu() const
    {
        return static_cast<int>(R.rows());
    }
    int ng() const
    {
        return static_cast<int>(C.rows());
    }
};

struct OcpQp
{
    // N + 1 stages
    std::vector<OcpQpStage> stages;
};

struct OcpQpSettings
{
    // HPIPM mode: "speed_abs", "speed", "balance", "robust"
    std::string mode = "balance";
    // stationarity, equality, inequality and complementarity tolerance
    double tolerance = 1e-8;
    int max_iterations = 50;
    // primal regularization of the Riccati factorization (0: HPIPM default)
    double regularization = 0.;
    // warm start from the previous solution (same dimensions)
    bool warm_start = false;
    // HPIPM interior-point arguments set after the mode's defaults, by
    // name: iter_max-style integers (pred_corr, cond_pred_corr, ric_alg,
    // split_step, itref_corr_max, itref_pred_max, lq_fact, abs_form,
    // comp_res_exit, comp_res_pred, comp_dual_sol_eq, var_init_scheme,
    // t_lam_min, update_fact_exit) and reals (mu0, alpha_min, reg_prim,
    // lam_min, t_min, tau_min, m_safe, tol_dual_gap)
    std::map<std::string, double> arguments;
};

/**
 * Multipliers: pi[k] (size nx[k+1]) for the dynamics, with the Lagrangian
 * term pi'(A x + B u + b - x+); y[k] for the general rows and yx[k], yu[k]
 * for the boxes, in the convention of QpProblem: positive where the upper
 * side is active, negative where the lower side is. sl[k], su[k]: the slacks
 * of the soft rows.
 */
struct OcpQpResult
{
    bool solved = false;
    int status = -1;
    std::string message;
    int iterations = 0;
    double max_residual = 0;
    // wall time: workspace allocation (when dimensions change), copying the
    // QP in, the interior-point solve, copying the solution out
    double seconds_allocate = 0, seconds_fill = 0, seconds_ipm = 0,
           seconds_extract = 0;
    bool allocated = false; // the workspaces were (re)made for this QP
    std::vector<Eigen::VectorXd> x, u, pi, y, yx, yu, sl, su;
};

class OcpQpSolver
{
  public:
    virtual ~OcpQpSolver() = default;
    virtual std::string name() const = 0;
    virtual OcpQpResult solve(const OcpQp &qp) = 0;
    /** Solve into result, reusing its storage. */
    virtual void solve(const OcpQp &qp, OcpQpResult &result)
    {
        result = solve(qp);
    }
    /** Forget the warm start and the workspaces. */
    virtual void reset() = 0;
};

/** "hpipm" when compiled in (HORIZON_WITH_HPIPM); throws otherwise. */
std::unique_ptr<OcpQpSolver> makeOcpQpSolver(const std::string &name,
                                             const OcpQpSettings &settings = {});

/** Backends compiled in. */
std::vector<std::string> availableOcpQpSolvers();

} // namespace horizon::ilqr
