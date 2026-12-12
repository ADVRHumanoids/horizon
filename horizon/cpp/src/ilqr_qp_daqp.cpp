#ifdef HORIZON_WITH_DAQP
#include "ilqr_qp_backends.h"

#include <cmath>
#include <limits>
#include <vector>

extern "C"
{
#include "api.h"
#include "constants.h"
#include "types.h"
#include "utils.h"
}

namespace horizon::ilqr
{
namespace
{
// DAQP's open-side sentinel.
double openSide(double v)
{
    const double inf = DAQP_INF;
    return std::max(-inf, std::min(inf, v));
}

class DaqpBackend final : public QpSolver
{
  public:
    explicit DaqpBackend(const QpSettings &s) : _s(s)
    {
        daqp_default_settings(&_settings);
        const double tolerance = std::isnan(s.tolerance) ? 1e-9 : s.tolerance;
        _settings.primal_tol = tolerance;
        _settings.dual_tol = tolerance;
        _settings.iter_limit = s.max_iterations > 0 ? s.max_iterations : 10000;
    }
    ~DaqpBackend() override { release(); }
    std::string name() const override { return "daqp"; }
    void reset() override { release(); }

    QpResult solve(const QpProblem &qp, const Eigen::VectorXd *) override
    {
        const int n = qp.H.rows(), m = qp.A.rows();
        // The problem buffers outlive the call: the workspace points at them.
        _H = qp.H;
        _f = qp.g;
        _A = qp.A; // DAQP stores constraint rows contiguously
        _lo.resize(m);
        _up.resize(m);
        _sense.assign(m, 0);
        for (int i = 0; i < m; ++i)
        {
            _lo[i] = openSide(qp.l[i]);
            _up[i] = openSide(qp.u[i]);
        }
        _problem = DAQPProblem{};
        _problem.n = n;
        _problem.m = m;
        _problem.ms = 0;
        _problem.H = _H.data();
        _problem.f = _f.data();
        _problem.A = _A.data();
        _problem.bupper = _up.data();
        _problem.blower = _lo.data();
        _problem.sense = _sense.data();

        bool hot = _ready && _n == n && _m == m;
        if (hot)
        {
            // Hot start: the previous working set (active flag and side) of
            // the inequality rows seeds the new solve.
            for (int i = 0; i < m; ++i)
            {
                _sense[i] = qp.l[i] == qp.u[i] ? kEquality : _work.sense[i] & (ACTIVE | LOWER);
            }
            if (update_ldp(UPDATE_Rinv | UPDATE_M | UPDATE_v | UPDATE_d | UPDATE_sense, &_work,
                           &_problem) < 0)
            {
                release();
                hot = false;
            }
        }
        if (!hot)
        {
            release();
            for (int i = 0; i < m; ++i)
            {
                _sense[i] = qp.l[i] == qp.u[i] ? kEquality : 0;
            }
            _work = DAQPWorkspace{};
            _work.settings = &_settings;
            if (setup_daqp(&_problem, &_work, nullptr) < 0)
            {
                _work.settings = nullptr; // setup released the rest
                QpResult out;
                out.status = "setup failed (H not positive definite?)";
                return out;
            }
            _ready = true;
            _n = n;
            _m = m;
        }
        Eigen::VectorXd x(n), lam(m);
        DAQPResult result{};
        result.x = x.data();
        result.lam = lam.data();
        daqp_solve(&result, &_work);
        QpResult out;
        out.solved = result.exitflag == EXIT_OPTIMAL || result.exitflag == EXIT_SOFT_OPTIMAL;
        out.status = "exit flag " + std::to_string(result.exitflag);
        out.iterations = result.iter;
        out.x = x;
        out.y = lam;
        if (!out.solved)
        {
            release(); // do not hot-start from a failed working set
        }
        return out;
    }

  private:
    static constexpr int kEquality = ACTIVE | IMMUTABLE;

    void release()
    {
        if (_ready)
        {
            _work.settings = nullptr; // ours, not the workspace's
            free_daqp_workspace(&_work);
            free_daqp_ldp(&_work);
            _ready = false;
        }
    }

    QpSettings _s;
    DAQPSettings _settings;
    DAQPWorkspace _work{};
    DAQPProblem _problem{};
    bool _ready = false;
    int _n = 0, _m = 0;
    Eigen::MatrixXd _H;
    Eigen::VectorXd _f, _lo, _up;
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> _A;
    std::vector<int> _sense;
};

} // namespace

std::unique_ptr<QpSolver> qp::makeDaqp(const QpSettings &s)
{
    return std::make_unique<DaqpBackend>(s);
}

} // namespace horizon::ilqr
#endif
