#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace horizon::ilqr
{

/**
 * Convex QP with two-sided linear constraints:
 *
 *     min  1/2 x'Hx + g'x      s.t.  l <= A x <= u
 *
 * A row with l == u is an equality; l = -inf or u = +inf leaves a side open.
 * Multipliers y use the convention  H x + g + A'y = 0, so y > 0 where the
 * upper side is active and y < 0 where the lower side is.
 */
struct QpProblem
{
    Eigen::MatrixXd H;
    Eigen::VectorXd g;
    Eigen::MatrixXd A;
    Eigen::VectorXd l, u;
};

struct QpSettings
{
    // Absolute and relative KKT tolerance; NaN selects the backend's default:
    //   DAQP   1e-9  (active set: exact up to round-off)
    //   OSQP   1e-3  then polishing recovers the exact solution; ADMM needs
    //                thousands of iterations more for tight tolerances here
    //   ProxQP 1e-6  its reliable floor on the IK QPs: tighter, some take
    //                ~4000 iterations or never certify
    double tolerance = std::numeric_limits<double>::quiet_NaN();
    // 0 selects the backend's default: 10000 (OSQP, DAQP); for ProxQP this
    // caps outer iterations, 50 by default, with at most 300 inner ones each.
    int max_iterations = 0;
    bool verbose = false;
};

struct QpResult
{
    bool solved = false;
    std::string status;
    int iterations = 0;
    Eigen::VectorXd x, y;
};

/**
 * One backend. An instance keeps what it can reuse between consecutive solves
 * of problems with the same dimensions (factorization patterns, workspaces,
 * previous solution) and rebuilds itself when the dimensions change, so the
 * iLQR initial-state step of a real-time iteration is warm-started.
 */
class QpSolver
{
  public:
    virtual ~QpSolver() = default;
    virtual std::string name() const = 0;
    /** x0, if given, warm-starts backends that can use a primal guess. */
    virtual QpResult solve(const QpProblem &qp, const Eigen::VectorXd *x0 = nullptr) = 0;
    /** Forget any warm start. */
    virtual void reset() = 0;
};

/** Backends compiled in, among "osqp", "proxqp", "daqp". */
std::vector<std::string> availableQpSolvers();

/** Throws std::invalid_argument for an unknown or not compiled-in backend. */
std::unique_ptr<QpSolver> makeQpSolver(const std::string &name,
                                       const QpSettings &settings = {});

} // namespace horizon::ilqr
