// HPIPM backend of the structured OCP-QP step (HORIZON_WITH_HPIPM).
#include "ilqr/ocp_qp_solver.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>

#ifdef HORIZON_WITH_HPIPM
extern "C"
{
#include <hpipm_d_ocp_qp.h>
#include <hpipm_d_ocp_qp_dim.h>
#include <hpipm_d_ocp_qp_ipm.h>
#include <hpipm_d_ocp_qp_sol.h>
}
#endif

namespace horizon::ilqr
{

#ifdef HORIZON_WITH_HPIPM
namespace
{

// Bounds HPIPM sees for an open side (masked out, finite for the arithmetic).
constexpr double kOpen = 1e12;

struct Buffer
{
    void *data = nullptr;
    void resize(hpipm_size_t size)
    {
        std::free(data);
        data = std::calloc(1, size);
        if (!data)
        {
            throw std::bad_alloc();
        }
    }
    ~Buffer()
    {
        std::free(data);
    }
};

char *field(const char *name)
{
    return const_cast<char *>(name);
}

hpipm_mode parse_mode(const std::string &mode)
{
    if (mode == "speed_abs")
        return SPEED_ABS;
    if (mode == "speed")
        return SPEED;
    if (mode == "balance")
        return BALANCE;
    if (mode == "robust")
        return ROBUST;
    throw std::invalid_argument("hpipm: unknown mode '" + mode + "'");
}

const char *status_message(int status)
{
    switch (status)
    {
    case SUCCESS:
        return "success";
    case MAX_ITER:
        return "maximum iterations";
    case MIN_STEP:
        return "minimum step length";
    case NAN_SOL:
        return "NaN in solution";
    case INCONS_EQ:
        return "inconsistent equality constraints";
    default:
        return "unknown";
    }
}

// One side of a bound vector: finite values, a mask of the finite entries.
void split(const Eigen::VectorXd &v, double sign, Eigen::VectorXd &value,
           Eigen::VectorXd &mask)
{
    value.resize(v.size());
    mask.resize(v.size());
    for (int i = 0; i < v.size(); i++)
    {
        const bool finite = std::isfinite(v[i]);
        value[i] = finite ? v[i] : sign * kOpen;
        mask[i] = finite ? 1. : 0.;
    }
}

class HpipmSolver final : public OcpQpSolver
{
  public:
    explicit HpipmSolver(const OcpQpSettings &settings) : _settings(settings)
    {
        parse_mode(settings.mode); // validate early
    }

    std::string name() const override
    {
        return "hpipm";
    }

    void reset() override
    {
        _dims.clear();
        _has_solution = false;
    }

    OcpQpResult solve(const OcpQp &qp) override
    {
        OcpQpResult result;
        solve(qp, result);
        return result;
    }

    void solve(const OcpQp &qp, OcpQpResult &result) override
    {
        const int N = static_cast<int>(qp.stages.size()) - 1;
        if (N < 0)
        {
            throw std::invalid_argument("hpipm: empty OCP QP");
        }
        check(qp);
        // per stage: nx nu nbx nbu ng ns nbxe nbue nge
        auto &dims = _dims_scratch;
        dims.clear();
        for (const auto &s : qp.stages)
        {
            int nbxe = 0, nbue = 0, nge = 0;
            for (size_t i = 0; i < s.idxbx.size(); i++)
                nbxe += s.lbx[i] == s.ubx[i];
            for (size_t i = 0; i < s.idxbu.size(); i++)
                nbue += s.lbu[i] == s.ubu[i];
            for (int i = 0; i < s.ng(); i++)
                nge += s.lg[i] == s.ug[i];
            dims.insert(dims.end(),
                        {s.nx(), s.nu(), int(s.idxbx.size()),
                         int(s.idxbu.size()), s.ng(), int(s.soft.size()),
                         nbxe, nbue, nge});
        }
        using Clock = std::chrono::steady_clock;
        auto seconds = [](Clock::time_point a, Clock::time_point b)
        { return std::chrono::duration<double>(b - a).count(); };
        const auto t0 = Clock::now();
        const bool reallocated = dims != _dims;
        if (reallocated)
        {
            allocate(N, dims);
        }
        const auto t1 = Clock::now();
        fill(qp);

        if (_settings.warm_start && _has_solution)
        {
            int one = 1;
            d_ocp_qp_ipm_arg_set_warm_start(&one, &_arg);
        }
        const auto t2 = Clock::now();
        d_ocp_qp_ipm_solve(&_qp, &_sol, &_arg, &_ws);
        const auto t3 = Clock::now();

        result.seconds_allocate = seconds(t0, t1);
        result.allocated = reallocated;
        result.seconds_fill = seconds(t1, t2);
        result.seconds_ipm = seconds(t2, t3);
        d_ocp_qp_ipm_get_status(&_ws, &result.status);
        d_ocp_qp_ipm_get_iter(&_ws, &result.iterations);
        double res[4];
        d_ocp_qp_ipm_get(field("max_res_stat"), &_ws, &res[0]);
        d_ocp_qp_ipm_get(field("max_res_eq"), &_ws, &res[1]);
        d_ocp_qp_ipm_get(field("max_res_ineq"), &_ws, &res[2]);
        d_ocp_qp_ipm_get(field("max_res_comp"), &_ws, &res[3]);
        result.max_residual = std::max({res[0], res[1], res[2], res[3]});
        result.solved = result.status == SUCCESS;
        result.message = status_message(result.status);
        extract(qp, result);
        result.seconds_extract = seconds(t3, Clock::now());
        _has_solution = result.status != NAN_SOL;
    }

  private:
    void check(const OcpQp &qp) const
    {
        const int N = static_cast<int>(qp.stages.size()) - 1;
        for (int k = 0; k <= N; k++)
        {
            const auto &s = qp.stages[k];
            const int nx = s.nx(), nu = s.nu();
            auto fail = [k](const std::string &what)
            {
                throw std::invalid_argument("hpipm: stage " +
                                            std::to_string(k) + ": " + what);
            };
            if (s.Q.cols() != nx || s.q.size() != nx || s.R.cols() != nu ||
                s.r.size() != nu || s.S.rows() != nu || s.S.cols() != nx)
                fail("cost sizes");
            if (k < N)
            {
                const int nx1 = qp.stages[k + 1].nx();
                if (s.A.rows() != nx1 || s.A.cols() != nx ||
                    s.B.rows() != nx1 || s.B.cols() != nu || s.b.size() != nx1)
                    fail("dynamics sizes");
            }
            else if (nu != 0)
                fail("the last stage has no input");
            if (s.lbx.size() != int(s.idxbx.size()) ||
                s.ubx.size() != int(s.idxbx.size()) ||
                s.lbu.size() != int(s.idxbu.size()) ||
                s.ubu.size() != int(s.idxbu.size()))
                fail("box sizes");
            for (int i : s.idxbx)
                if (i < 0 || i >= nx)
                    fail("state box index");
            for (int i : s.idxbu)
                if (i < 0 || i >= nu)
                    fail("input box index");
            if (s.C.cols() != nx || s.D.rows() != s.ng() || s.D.cols() != nu ||
                s.lg.size() != s.ng() || s.ug.size() != s.ng())
                fail("general constraint sizes");
            const int ns = int(s.soft.size());
            if (s.Zl.size() != ns || s.Zu.size() != ns || s.zl.size() != ns ||
                s.zu.size() != ns)
                fail("slack weight sizes");
            for (int i : s.soft)
                if (i < 0 || i >= s.ng())
                    fail("soft row index");
            if (!(s.lbx.array() <= s.ubx.array()).all() ||
                !(s.lbu.array() <= s.ubu.array()).all() ||
                !(s.lg.array() <= s.ug.array()).all())
                fail("lower bound above upper bound");
        }
    }

    void allocate(int N, const std::vector<int> &dims)
    {
        _dims = dims;
        _has_solution = false;
        _dim_mem.resize(d_ocp_qp_dim_memsize(N));
        d_ocp_qp_dim_create(N, &_dim, _dim_mem.data);
        const char *names[] = {"nx",  "nu",   "nbx",  "nbu", "ng",
                               "ns",  "nbxe", "nbue", "nge"};
        for (int k = 0; k <= N; k++)
            for (int j = 0; j < 9; j++)
                d_ocp_qp_dim_set(field(names[j]), k, dims[9 * k + j], &_dim);

        _qp_mem.resize(d_ocp_qp_memsize(&_dim));
        d_ocp_qp_create(&_dim, &_qp, _qp_mem.data);
        _sol_mem.resize(d_ocp_qp_sol_memsize(&_dim));
        d_ocp_qp_sol_create(&_dim, &_sol, _sol_mem.data);
        _arg_mem.resize(d_ocp_qp_ipm_arg_memsize(&_dim));
        d_ocp_qp_ipm_arg_create(&_dim, &_arg, _arg_mem.data);
        d_ocp_qp_ipm_arg_set_default(parse_mode(_settings.mode), &_arg);
        double tol = _settings.tolerance;
        d_ocp_qp_ipm_arg_set_tol_stat(&tol, &_arg);
        d_ocp_qp_ipm_arg_set_tol_eq(&tol, &_arg);
        d_ocp_qp_ipm_arg_set_tol_ineq(&tol, &_arg);
        d_ocp_qp_ipm_arg_set_tol_comp(&tol, &_arg);
        int iter_max = _settings.max_iterations;
        d_ocp_qp_ipm_arg_set_iter_max(&iter_max, &_arg);
        if (_settings.regularization > 0)
        {
            double reg = _settings.regularization;
            d_ocp_qp_ipm_arg_set_reg_prim(&reg, &_arg);
        }
        int zero = 0;
        d_ocp_qp_ipm_arg_set_warm_start(&zero, &_arg);
        apply_arguments();
        _ws_mem.resize(d_ocp_qp_ipm_ws_memsize(&_dim, &_arg));
        d_ocp_qp_ipm_ws_create(&_dim, &_arg, &_ws, _ws_mem.data);
    }

    void apply_arguments()
    {
        for (const auto &[name, value] : _settings.arguments)
        {
            const int i = int(value);
            if (name == "itref_corr_max")
                _arg.itref_corr_max = i;
            else if (name == "itref_pred_max")
                _arg.itref_pred_max = i;
            else if (name == "lq_fact")
                _arg.lq_fact = i;
            else if (name == "abs_form")
                _arg.abs_form = i;
            else
            {
                static const std::set<std::string> ints = {
                    "pred_corr", "cond_pred_corr", "ric_alg", "split_step",
                    "comp_res_exit", "comp_res_pred", "comp_dual_sol_eq",
                    "var_init_scheme", "t_lam_min", "update_fact_exit"};
                static const std::set<std::string> reals = {
                    "mu0", "alpha_min", "reg_prim", "lam_min", "t_min",
                    "tau_min", "m_safe", "tol_dual_gap"};
                int iv = i;
                double rv = value;
                if (ints.count(name))
                    d_ocp_qp_ipm_arg_set(const_cast<char *>(name.c_str()), &iv,
                                         &_arg);
                else if (reals.count(name))
                    d_ocp_qp_ipm_arg_set(const_cast<char *>(name.c_str()), &rv,
                                         &_arg);
                else
                    throw std::invalid_argument(
                        "hpipm: unknown interior-point argument '" + name + "'");
            }
        }
    }

    void fill(const OcpQp &qp)
    {
        const int N = static_cast<int>(qp.stages.size()) - 1;
        auto &value = _value, &mask = _mask;
        auto &idx = _idx;
        for (int k = 0; k <= N; k++)
        {
            const auto &s = qp.stages[k];
            if (k < N)
            {
                set("A", k, s.A.data());
                set("B", k, s.B.data());
                set("b", k, s.b.data());
            }
            set("Q", k, s.Q.data());
            set("q", k, s.q.data());
            if (s.nu() > 0)
            {
                set("R", k, s.R.data());
                set("S", k, s.S.data());
                set("r", k, s.r.data());
            }
            if (!s.idxbx.empty())
            {
                idx = s.idxbx;
                d_ocp_qp_set(field("idxbx"), k, idx.data(), &_qp);
                bound("lbx", "lbx_mask", k, s.lbx, -1., value, mask);
                bound("ubx", "ubx_mask", k, s.ubx, 1., value, mask);
            }
            if (!s.idxbu.empty())
            {
                idx = s.idxbu;
                d_ocp_qp_set(field("idxbu"), k, idx.data(), &_qp);
                bound("lbu", "lbu_mask", k, s.lbu, -1., value, mask);
                bound("ubu", "ubu_mask", k, s.ubu, 1., value, mask);
            }
            if (s.ng() > 0)
            {
                set("C", k, s.C.data());
                if (s.nu() > 0)
                    set("D", k, s.D.data());
                bound("lg", "lg_mask", k, s.lg, -1., value, mask);
                bound("ug", "ug_mask", k, s.ug, 1., value, mask);
            }
            // equalities: indices within each kind
            idx.clear();
            for (size_t i = 0; i < s.idxbx.size(); i++)
                if (s.lbx[i] == s.ubx[i])
                    idx.push_back(int(i));
            if (!idx.empty())
                d_ocp_qp_set(field("idxbxe"), k, idx.data(), &_qp);
            idx.clear();
            for (size_t i = 0; i < s.idxbu.size(); i++)
                if (s.lbu[i] == s.ubu[i])
                    idx.push_back(int(i));
            if (!idx.empty())
                d_ocp_qp_set(field("idxbue"), k, idx.data(), &_qp);
            idx.clear();
            for (int i = 0; i < s.ng(); i++)
                if (s.lg[i] == s.ug[i])
                    idx.push_back(i);
            if (!idx.empty())
                d_ocp_qp_set(field("idxge"), k, idx.data(), &_qp);
            // soft rows: indices in the stacked [bu, bx, g] constraints
            if (!s.soft.empty())
            {
                idx.clear();
                const int offset = int(s.idxbu.size() + s.idxbx.size());
                for (int i : s.soft)
                    idx.push_back(offset + i);
                d_ocp_qp_set(field("idxs"), k, idx.data(), &_qp);
                set("Zl", k, s.Zl.data());
                set("Zu", k, s.Zu.data());
                set("zl", k, s.zl.data());
                set("zu", k, s.zu.data());
                value.setZero(s.soft.size());
                set("lls", k, value.data());
                set("lus", k, value.data());
            }
        }
    }

    void set(const char *name, int k, const double *data)
    {
        d_ocp_qp_set(field(name), k, const_cast<double *>(data), &_qp);
    }

    void bound(const char *name, const char *mask_name, int k,
               const Eigen::VectorXd &v, double sign, Eigen::VectorXd &value,
               Eigen::VectorXd &mask)
    {
        split(v, sign, value, mask);
        set(name, k, value.data());
        set(mask_name, k, mask.data());
    }

    void extract(const OcpQp &qp, OcpQpResult &result)
    {
        const int N = static_cast<int>(qp.stages.size()) - 1;
        result.x.resize(N + 1);
        result.u.resize(N + 1);
        result.pi.resize(N);
        result.y.resize(N + 1);
        result.yx.resize(N + 1);
        result.yu.resize(N + 1);
        result.sl.resize(N + 1);
        result.su.resize(N + 1);
        auto &lower = _value, &upper = _mask;
        for (int k = 0; k <= N; k++)
        {
            const auto &s = qp.stages[k];
            result.x[k].resize(s.nx());
            d_ocp_qp_sol_get_x(k, &_sol, result.x[k].data());
            result.u[k].resize(s.nu());
            if (s.nu() > 0)
                d_ocp_qp_sol_get_u(k, &_sol, result.u[k].data());
            if (k < N)
            {
                result.pi[k].resize(qp.stages[k + 1].nx());
                d_ocp_qp_sol_get_pi(k, &_sol, result.pi[k].data());
            }
            auto pair = [&](const char *lo, const char *up, int n,
                            Eigen::VectorXd &y)
            {
                y.resize(n);
                if (n == 0)
                    return;
                lower.resize(n);
                upper.resize(n);
                d_ocp_qp_sol_get(field(lo), k, &_sol, lower.data());
                d_ocp_qp_sol_get(field(up), k, &_sol, upper.data());
                y = upper - lower;
            };
            pair("lam_lg", "lam_ug", s.ng(), result.y[k]);
            pair("lam_lbx", "lam_ubx", int(s.idxbx.size()), result.yx[k]);
            pair("lam_lbu", "lam_ubu", int(s.idxbu.size()), result.yu[k]);
            const int ns = int(s.soft.size());
            result.sl[k].resize(ns);
            result.su[k].resize(ns);
            if (ns > 0)
            {
                d_ocp_qp_sol_get(field("sl"), k, &_sol, result.sl[k].data());
                d_ocp_qp_sol_get(field("su"), k, &_sol, result.su[k].data());
            }
        }
    }

    OcpQpSettings _settings;
    std::vector<int> _dims;
    // scratch kept between solves
    std::vector<int> _dims_scratch, _idx;
    Eigen::VectorXd _value, _mask;
    bool _has_solution = false;
    Buffer _dim_mem, _qp_mem, _sol_mem, _arg_mem, _ws_mem;
    d_ocp_qp_dim _dim{};
    d_ocp_qp _qp{};
    d_ocp_qp_sol _sol{};
    d_ocp_qp_ipm_arg _arg{};
    d_ocp_qp_ipm_ws _ws{};
};

} // namespace
#endif

std::vector<std::string> availableOcpQpSolvers()
{
#ifdef HORIZON_WITH_HPIPM
    return {"hpipm"};
#else
    return {};
#endif
}

std::unique_ptr<OcpQpSolver> makeOcpQpSolver(const std::string &name,
                                             const OcpQpSettings &settings)
{
#ifdef HORIZON_WITH_HPIPM
    if (name == "hpipm")
    {
        return std::make_unique<HpipmSolver>(settings);
    }
#endif
    throw std::invalid_argument("unknown or not compiled-in OCP QP solver '" +
                                name + "'");
}

} // namespace horizon::ilqr
