#ifdef HORIZON_WITH_OSQP
#include "ilqr_qp_backends.h"

#include <cmath>
#include <limits>

#include "osqp.h"

namespace horizon::ilqr
{
namespace
{

class OsqpBackend final : public QpSolver
{
  public:
    explicit OsqpBackend(const QpSettings &s) : _s(s) {}
    ~OsqpBackend() override { release(); }
    std::string name() const override { return "osqp"; }
    void reset() override { release(); }

    QpResult solve(const QpProblem &qp, const Eigen::VectorXd *x0) override
    {
        const OSQPInt n = qp.H.rows(), m = qp.A.rows();
        // Full dense patterns (explicit zeros), so later problems of the same
        // size only update the numerical values.
        std::vector<OSQPFloat> Px, Ax;
        std::vector<OSQPInt> Pi, Pp, Ai, Ap;
        Pp.push_back(0);
        for (OSQPInt j = 0; j < n; ++j)
        {
            for (OSQPInt i = 0; i <= j; ++i)
            {
                Px.push_back(qp.H(i, j));
                Pi.push_back(i);
            }
            Pp.push_back(Px.size());
        }
        Ap.push_back(0);
        for (OSQPInt j = 0; j < n; ++j)
        {
            for (OSQPInt i = 0; i < m; ++i)
            {
                Ax.push_back(qp.A(i, j));
                Ai.push_back(i);
            }
            Ap.push_back(Ax.size());
        }
        Eigen::VectorXd l = qp.l.cwiseMax(-OSQP_INFTY), u = qp.u.cwiseMin(OSQP_INFTY);
        l = l.cwiseMin(OSQP_INFTY);
        u = u.cwiseMax(-OSQP_INFTY);

        QpResult out;
        if (!_solver || _n != n || _m != m)
        {
            release();
            OSQPCscMatrix P, A;
            OSQPCscMatrix_set_data(&P, n, n, Px.size(), Px.data(), Pi.data(), Pp.data());
            OSQPCscMatrix_set_data(&A, m, n, Ax.size(), Ax.data(), Ai.data(), Ap.data());
            OSQPSettings settings;
            osqp_set_default_settings(&settings);
            settings.verbose = _s.verbose;
            const double tolerance = std::isnan(_s.tolerance) ? 1e-3 : _s.tolerance;
            settings.eps_abs = tolerance;
            settings.eps_rel = tolerance;
            settings.max_iter = _s.max_iterations > 0 ? _s.max_iterations : 10000;
            settings.polishing = 1;
            settings.warm_starting = 1;
            settings.check_termination = 5;
            if (osqp_setup(&_solver, &P, qp.g.data(), &A, l.data(), u.data(), m, n, &settings))
            {
                _solver = nullptr;
                out.status = "setup failed";
                return out;
            }
            _n = n;
            _m = m;
        }
        else
        {
            osqp_update_data_mat(_solver, Px.data(), nullptr, Px.size(), Ax.data(), nullptr, Ax.size());
            osqp_update_data_vec(_solver, qp.g.data(), l.data(), u.data());
        }
        if (x0)
        {
            osqp_warm_start(_solver, x0->data(), nullptr);
        }
        osqp_solve(_solver);
        out.iterations = _solver->info->iter;
        if (std::isnan(_s.tolerance) && _solver->info->status_polish != 1)
        {
            // Polishing missed the active set at the loose default tolerance:
            // continue the same (warm) ADMM run to a tight one, then polish again.
            OSQPSettings tight = *_solver->settings;
            tight.eps_abs = tight.eps_rel = 1e-9;
            osqp_update_settings(_solver, &tight);
            osqp_solve(_solver);
            out.iterations += _solver->info->iter;
            tight.eps_abs = tight.eps_rel = 1e-3;
            osqp_update_settings(_solver, &tight);
        }
        const auto &info = *_solver->info;
        out.status = info.status;
        out.solved = info.status_val == OSQP_SOLVED;
        out.x = Eigen::Map<Eigen::VectorXd>(_solver->solution->x, n);
        out.y = Eigen::Map<Eigen::VectorXd>(_solver->solution->y, m);
        return out;
    }

  private:
    void release()
    {
        if (_solver)
        {
            osqp_cleanup(_solver);
            _solver = nullptr;
        }
    }
    QpSettings _s;
    OSQPSolver *_solver = nullptr;
    OSQPInt _n = 0, _m = 0;
};
} // namespace

std::unique_ptr<QpSolver> qp::makeOsqp(const QpSettings &s)
{
    return std::make_unique<OsqpBackend>(s);
}

} // namespace horizon::ilqr
#endif
