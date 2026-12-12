#ifdef HORIZON_WITH_PROXQP
#include "ilqr_qp_backends.h"

#include <cmath>
#include <limits>

#include <proxsuite/proxqp/dense/dense.hpp>

namespace horizon::ilqr
{
namespace
{
// ProxQP treats only |bound| > 1e20 as open: 1e20 itself is a real bound.
double openSide(double v)
{
    const double inf = proxsuite::helpers::infinite_bound<double>::value();
    return std::max(-inf, std::min(inf, v));
}

class ProxqpBackend final : public QpSolver
{
  public:
    explicit ProxqpBackend(const QpSettings &s) : _s(s) {}
    std::string name() const override { return "proxqp"; }
    void reset() override { _qp.reset(); }

    QpResult solve(const QpProblem &qp, const Eigen::VectorXd *) override
    {
        // Reuses the workspace of the previous problem of the same dimensions.
        using namespace proxsuite::proxqp;
        const int n = qp.H.rows(), m = qp.A.rows();
        // Split into equalities (A x = b) and two-sided inequalities (l <= C x <= u).
        std::vector<int> eq, in;
        for (int i = 0; i < m; ++i)
        {
            (qp.l[i] == qp.u[i] ? eq : in).push_back(i);
        }
        Eigen::MatrixXd Ae(eq.size(), n), Ci(in.size(), n);
        Eigen::VectorXd be(eq.size()), li(in.size()), ui(in.size());
        for (size_t r = 0; r < eq.size(); ++r)
        {
            Ae.row(r) = qp.A.row(eq[r]);
            be[r] = qp.u[eq[r]];
        }
        for (size_t r = 0; r < in.size(); ++r)
        {
            Ci.row(r) = qp.A.row(in[r]);
            li[r] = openSide(qp.l[in[r]]);
            ui[r] = openSide(qp.u[in[r]]);
        }
        // A fresh solver every call. Reusing the workspace (update(), even
        // with NO_INITIAL_GUESS and a new preconditioner) carried state across
        // steps: in one IK solve a QP that takes 10 iterations from scratch ran
        // 1.5 million inner iterations, and warm starting from the previous
        // result took 700-30000 iterations instead of ~20 once the active set
        // moved. Setup is negligible next to the factorizations of a solve.
        _qp = std::make_unique<dense::QP<double>>(n, eq.size(), in.size());
        _qp->settings.eps_abs = std::isnan(_s.tolerance) ? 1e-6 : _s.tolerance;
        _qp->settings.eps_rel = 0;
        // Without the gap test ProxQP stops at feasible, dual-feasible points
        // that miss complementarity: on a 2-variable QP with eps_abs = 1e-6 it
        // returned a multiplier of 3.5 on a row with a 2.4e-3 slack, i.e. a
        // step 1e-3 away from the optimum.
        _qp->settings.check_duality_gap = true;
        _qp->settings.eps_duality_gap_abs = _qp->settings.eps_abs;
        _qp->settings.eps_duality_gap_rel = 0;
        // Iteration caps that fail fast: some IK QPs are fragile for ProxQP
        // (the same QP takes 10, 250-460 or, built with FMA, never-ending NaN
        // iterations depending on rounding alone: 1000 outer x 1500 inner
        // iterations, seconds, with the library defaults). Converging solves
        // here take 7-9 outer and at most ~60 inner iterations each.
        _qp->settings.max_iter = _s.max_iterations > 0 ? _s.max_iterations : 50;
        _qp->settings.max_iter_in = 300;
        _qp->settings.verbose = _s.verbose;
        _qp->settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
        _qp->init(qp.H, qp.g, Ae, be, Ci, li, ui);
        _qp->solve();
        QpResult out;
        out.solved = _qp->results.info.status == QPSolverOutput::PROXQP_SOLVED &&
                     _qp->results.x.allFinite();
        out.status = std::to_string(static_cast<int>(_qp->results.info.status));
        out.iterations = _qp->results.info.iter;
        out.x = _qp->results.x;
        out.y = Eigen::VectorXd::Zero(m);
        for (size_t r = 0; r < eq.size(); ++r)
        {
            out.y[eq[r]] = _qp->results.y[r];
        }
        for (size_t r = 0; r < in.size(); ++r)
        {
            out.y[in[r]] = _qp->results.z[r];
        }
        return out;
    }

  private:
    QpSettings _s;
    std::unique_ptr<proxsuite::proxqp::dense::QP<double>> _qp;
};
} // namespace

std::unique_ptr<QpSolver> qp::makeProxqp(const QpSettings &s)
{
    return std::make_unique<ProxqpBackend>(s);
}

} // namespace horizon::ilqr
#endif
