// Step of the iLQR from a structured OCP QP (ilqr.step_solver = hpipm): the
// multiple-shooting linearization of every node with the equality
// constraints, the inequalities (hard or soft rows), and the state and input
// bounds as hard rows; written like kkt_solve, so the line search, the merit
// and the stopping criteria are unchanged.
#include "ilqr/ilqr.h"
#include "ilqr/ilqr_impl.h"

#include <algorithm>
#include <chrono>

namespace
{
double violation(double g, double lb, double ub)
{
    return std::max({0.0, lb - g, g - ub});
}
} // namespace

bool IterativeLQR::ocp_qp_solve()
{
    TIC(ocp_qp_solve);
    try
    {
        // Non-convex or ill-conditioned models: retry with a larger
        // regularization, which the line search reduces again on accepted
        // steps.
        for (int attempt = 0; attempt < 12; ++attempt)
        {
            // A failed QP with hard inequality rows is often infeasible (the
            // linearization of rows the iterate violates): retry elastic,
            // the hard rows relaxed by L1 slacks.
            if (ocp_qp_attempt(false) ||
                (_ocp_qp_elastic > 0 && has_inequality_rows() &&
                 ocp_qp_attempt(true)))
            {
                return true;
            }
            if (!increase_regularization())
            {
                return false;
            }
        }
    }
    catch (const ilqr::RegularizationLimit &)
    {
    }
    return false;
}

bool IterativeLQR::has_inequality_rows() const
{
    for (int k = 0; k <= _N; ++k)
    {
        if (_inequality[k]->is_valid())
        {
            return true;
        }
    }
    for (const auto &reg : _batched_ineq)
    {
        if (!reg.soft())
        {
            return true;
        }
    }
    return false;
}

bool IterativeLQR::ocp_qp_attempt(bool elastic)
{
    _ocp_qp.stages.resize(_N + 1);
    _ocp_qp_kept_hard.resize(_N + 1);
    _ocp_qp_kept_soft.resize(_N + 1);
    _ocp_qp_box_coordinates.resize(_N + 1);
    std::vector<int> nrows(_N + 1, 0), neq_rows(_N + 1, 0),
        nhard_rows(_N + 1, 0), nsoft_rows(_N + 1, 0);
    std::vector<double> soft_now(_N + 1, 0.0);

    auto fill = [&](int k)
    {
        auto &s = _ocp_qp.stages[k];
        const int nu = k < _N ? _nu : 0;
        const auto x = state(k);
        const auto u = input(std::min(k, _N - 1));

        // cost, regularized like kkt_solve
        s.Q = _cost[k].Q();
        s.Q.diagonal().array() += _hxx_reg;
        s.q = _cost[k].q();
        if (nu > 0)
        {
            s.R = _cost[k].R();
            s.R.diagonal().array() += _huu_reg;
            s.S = _cost[k].P();
            s.r = _cost[k].r();
            s.A = _dyn[k].A();
            s.B = _dyn[k].B();
            s.b = _dyn[k].d; // dx+ = A dx + B du + d
        }
        else
        {
            s.R.resize(0, 0);
            s.S.resize(0, _nx);
            s.r.resize(0);
            s.A.resize(0, _nx);
            s.B.resize(0, 0);
            s.b.resize(0);
        }

        // rows: equality constraints, state equalities, hard inequalities,
        // soft inequalities, state inequality bounds
        auto &eq = _constraint[k];
        const int neq = eq.is_valid() ? eq.size() : 0;
        Eigen::MatrixXd Cs;
        Eigen::VectorXd hs;
        stateEquality(k, Cs, hs);
        auto &hard = *_inequality[k];
        auto &soft = *_soft_inequality[k];
        const int nh = hard.is_valid() ? hard.size() : 0;
        const int nsoft = soft.is_valid() ? soft.size() : 0;
        if (nh > 0)
        {
            hard.linearize(x, u, k);
        }
        if (nsoft > 0)
        {
            soft.linearize(x, u, k);
        }
        // Screening: rows with more slack than _ocp_qp_screening are left
        // out of the QP (they still count in the violation and the merit).
        auto keep_rows = [&](VecConstRef g, const Eigen::VectorXd &lb,
                             const Eigen::VectorXd &ub, std::vector<int> &kept)
        {
            kept.clear();
            for (int i = 0; i < g.size(); ++i)
            {
                const double slack = std::min(g[i] - lb[i], ub[i] - g[i]);
                if (!(slack > _ocp_qp_screening))
                {
                    kept.push_back(i);
                }
            }
        };
        auto &kept_hard = _ocp_qp_kept_hard[k];
        auto &kept_soft = _ocp_qp_kept_soft[k];
        kept_hard.clear();
        kept_soft.clear();
        if (nh > 0)
        {
            keep_rows(hard.h(), _ineq_lb[k], _ineq_ub[k], kept_hard);
        }
        if (nsoft > 0)
        {
            keep_rows(soft.h(), _soft_lb[k], _soft_ub[k], kept_soft);
        }
        // State bounds: boxes on the tangent step where the retraction row
        // of the coordinate is a unit vector (Euclidean coordinates),
        // general rows otherwise.
        std::vector<int> xbounded;
        auto &box_coordinates = _ocp_qp_box_coordinates[k];
        box_coordinates.clear();
        s.idxbx.clear();
        const Eigen::MatrixXd *Rx = nullptr;
        for (int j = 0; j < _ns; ++j)
        {
            if (!(_x_lb(j, k) < _x_ub(j, k) &&
                  (std::isfinite(_x_lb(j, k)) || std::isfinite(_x_ub(j, k)))))
            {
                continue;
            }
            if (!Rx)
            {
                Rx = &_evaluation_contexts.at(k)->geometry->retraction(*_space,
                                                                       x);
            }
            int index = -1, nonzeros = 0;
            for (int i = 0; i < _nx; ++i)
            {
                if ((*Rx)(j, i) != 0)
                {
                    ++nonzeros;
                    index = (*Rx)(j, i) == 1 ? i : -1;
                }
            }
            if (nonzeros == 1 && index >= 0 &&
                std::find(s.idxbx.begin(), s.idxbx.end(), index) ==
                    s.idxbx.end())
            {
                s.idxbx.push_back(index);
                box_coordinates.push_back(j);
            }
            else
            {
                xbounded.push_back(j);
            }
        }
        s.lbx.resize(s.idxbx.size());
        s.ubx.resize(s.idxbx.size());
        for (std::size_t i = 0; i < box_coordinates.size(); ++i)
        {
            const int j = box_coordinates[i];
            s.lbx[i] = _x_lb(j, k) - x(j);
            s.ubx[i] = _x_ub(j, k) - x(j);
        }
        const int nb = xbounded.size();
        // batched inequality rows (state-only, tangent Jacobians of the
        // rows at most the screening distance from their bound)
        struct BatchedRow
        {
            const BatchedInequality *reg;
            int bk, slot, row;
        };
        std::vector<BatchedRow> batched_hard, batched_soft;
        double batched_penalty = 0;
        for (const auto &reg : _batched_ineq)
        {
            const int bk = reg.node_to_batch[k];
            if (bk < 0)
            {
                continue;
            }
            const auto v = reg.batch->values(bk);
            if (reg.soft())
            {
                for (int i = 0; i < v.size(); ++i)
                {
                    const double viol = violation(v[i], reg.lb[i], reg.ub[i]);
                    batched_penalty +=
                        reg.soft_l1 * viol + .5 * reg.soft_l2 * viol * viol;
                }
            }
            const auto &list = reg.batch->jacobianRows(bk);
            for (int slot = 0; slot < int(list.size()); ++slot)
            {
                const int i = list[slot];
                const double slack = std::min(v[i] - reg.lb[i], reg.ub[i] - v[i]);
                if (!(slack > _ocp_qp_screening))
                {
                    (reg.soft() ? batched_soft : batched_hard)
                        .push_back({&reg, bk, slot, i});
                }
            }
        }
        const int nkh = kept_hard.size() + batched_hard.size(),
                  nks = kept_soft.size() + batched_soft.size();
        const int ng = neq + hs.size() + nkh + nks + nb;
        s.C.setZero(ng, _nx);
        s.D.setZero(ng, nu);
        s.lg.resize(ng);
        s.ug.resize(ng);
        int row = 0;
        if (neq > 0)
        {
            s.C.topRows(neq) = eq.C();
            if (nu > 0)
            {
                s.D.topRows(neq) = eq.D();
            }
            s.lg.head(neq) = -eq.h();
            s.ug.head(neq) = -eq.h();
            row += neq;
        }
        if (hs.size() > 0)
        {
            s.C.middleRows(row, hs.size()) = Cs;
            s.lg.segment(row, hs.size()) = -hs;
            s.ug.segment(row, hs.size()) = -hs;
            row += hs.size();
        }
        neq_rows[k] = row;
        auto batched_row = [&](const BatchedRow &b)
        {
            const auto v = b.reg->batch->values(b.bk);
            const auto J = b.reg->batch->jacobian(b.bk);
            s.C.row(row).segment(b.reg->offset, J.cols()) = J.row(b.slot);
            s.lg[row] = b.reg->lb[b.row] - v[b.row];
            s.ug[row] = b.reg->ub[b.row] - v[b.row];
        };
        if (!kept_hard.empty())
        {
            const auto g = hard.h();
            for (int i : kept_hard)
            {
                s.C.row(row) = hard.C().row(i);
                if (nu > 0)
                {
                    s.D.row(row) = hard.D().row(i);
                }
                s.lg[row] = _ineq_lb[k][i] - g[i];
                s.ug[row] = _ineq_ub[k][i] - g[i];
                ++row;
            }
        }
        for (const auto &b : batched_hard)
        {
            batched_row(b);
            ++row;
        }
        // slacks: the hard rows when elastic, then the soft rows
        const int nel = elastic ? nkh : 0;
        nhard_rows[k] = nkh;
        nsoft_rows[k] = nks;
        s.soft.resize(nel + nks);
        s.zl.resize(nel + nks);
        s.Zl.resize(nel + nks);
        for (int r = 0; r < nel; ++r)
        {
            s.soft[r] = neq_rows[k] + r;
            s.zl[r] = _ocp_qp_elastic;
            s.Zl[r] = 0;
        }
        const double scale = _cost[k].scale;
        double penalty = batched_penalty;
        if (nsoft > 0)
        {
            const auto g = soft.h();
            for (int i = 0; i < nsoft; ++i)
            {
                const double v = violation(g[i], _soft_lb[k][i], _soft_ub[k][i]);
                penalty += _soft_l1[k][i] * v + .5 * _soft_l2[k][i] * v * v;
            }
            for (int r = 0; r < int(kept_soft.size()); ++r)
            {
                const int i = kept_soft[r];
                s.C.row(row) = soft.C().row(i);
                if (nu > 0)
                {
                    s.D.row(row) = soft.D().row(i);
                }
                s.lg[row] = _soft_lb[k][i] - g[i];
                s.ug[row] = _soft_ub[k][i] - g[i];
                s.soft[nel + r] = row;
                s.zl[nel + r] = scale * _soft_l1[k][i];
                s.Zl[nel + r] = scale * _soft_l2[k][i];
                ++row;
            }
        }
        soft_now[k] = scale * penalty;
        for (std::size_t r = 0; r < batched_soft.size(); ++r)
        {
            const auto &b = batched_soft[r];
            batched_row(b);
            const int index = nel + kept_soft.size() + r;
            s.soft[index] = row;
            s.zl[index] = scale * b.reg->soft_l1;
            s.Zl[index] = scale * b.reg->soft_l2;
            ++row;
        }
        s.zu = s.zl;
        s.Zu = s.Zl;
        for (int j : xbounded)
        {
            s.C.row(row) = Rx->row(j);
            s.lg[row] = _x_lb(j, k) - x(j);
            s.ug[row] = _x_ub(j, k) - x(j);
            ++row;
        }
        nrows[k] = row;

        // input bounds: boxes, equal bounds included
        s.idxbu.clear();
        if (nu > 0)
        {
            for (int j = 0; j < _nu; ++j)
            {
                if (_u_lb(j, k) == _u_ub(j, k) || std::isfinite(_u_lb(j, k)) ||
                    std::isfinite(_u_ub(j, k)))
                {
                    s.idxbu.push_back(j);
                }
            }
        }
        s.lbu.resize(s.idxbu.size());
        s.ubu.resize(s.idxbu.size());
        for (std::size_t i = 0; i < s.idxbu.size(); ++i)
        {
            const int j = s.idxbu[i];
            s.lbu[i] = _u_lb(j, k) - _utrj(j, k);
            s.ubu[i] = _u_ub(j, k) - _utrj(j, k);
        }
    };
    {
        TIC(ocp_qp_fill);
        parallel_for_nodes(fill, [&]() { fill(_N); });
    }

    const auto started = std::chrono::steady_clock::now();
    ilqr::OcpQpResult res;
    try
    {
        TIC(ocp_qp_backend);
        res = _ocp_qp_solver->solve(_ocp_qp);
    }
    catch (const std::exception &e)
    {
        res.solved = false;
        res.message = e.what();
    }
    _ocp_qp_info.seconds += std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count();
    ++_ocp_qp_info.calls;
    _ocp_qp_info.seconds_allocate += res.seconds_allocate;
    _ocp_qp_info.seconds_fill += res.seconds_fill;
    _ocp_qp_info.seconds_ipm += res.seconds_ipm;
    _ocp_qp_info.seconds_extract += res.seconds_extract;
    _ocp_qp_info.allocations += res.allocated;
    _ocp_qp_info.iterations += res.iterations;
    _ocp_qp_info.max_iterations =
        std::max(_ocp_qp_info.max_iterations, res.iterations);
    _ocp_qp_info.last_status = res.message;

    bool finite = res.x.size() == std::size_t(_N + 1);
    for (int k = 0; finite && k <= _N; ++k)
    {
        finite = res.x[k].allFinite() && res.u[k].allFinite() &&
            res.y[k].allFinite() && res.yu[k].allFinite() &&
            (k == _N || res.pi[k].allFinite());
    }
    // An interior point at the iteration limit is still a usable direction
    // when its residuals are small; the line search judges it.
    const bool usable =
        finite && (res.solved || (res.status == 1 && res.max_residual < 1e-6));
    if (!usable)
    {
        ++_ocp_qp_info.failures;
        if (_verbose)
        {
            std::cout << "[ilqr] OCP QP (" << _ocp_qp_info.backend
                      << ") failed: " << res.message << ", residual "
                      << res.max_residual << "\n";
        }
        _ocp_qp_solver->reset();
        return false;
    }

    // step and multipliers
    _bound_multiplier_max = 0;
    _soft_penalty_change = 0;
    _elastic_residual = 0;
    int rows = 0, active = 0;
    for (int k = 0; k <= _N; ++k)
    {
        const auto &s = _ocp_qp.stages[k];
        _dx.col(k) = res.x[k];
        if (k < _N)
        {
            _du.col(k) = res.u[k];
            _lam_x.col(k) = res.pi[k];
        }
        const int neq = _constraint[k].is_valid() ? _constraint[k].size() : 0;
        _lam_g[k] = res.y[k].head(neq);
        const auto &y = res.y[k];
        // rows: equalities | hard (elastic or not) | soft | state bounds
        const int soft_begin = neq_rows[k] + nhard_rows[k];
        const int soft_end = soft_begin + nsoft_rows[k];
        for (int i = neq; i < nrows[k]; ++i)
        {
            if (i >= soft_begin && i < soft_end)
            {
                continue;
            }
            // hard rows: their multipliers size the merit weight mu_c
            _bound_multiplier_max =
                std::max(_bound_multiplier_max, std::abs(y[i]));
            if (i >= neq_rows[k])
            {
                ++rows;
                active += std::abs(y[i]) > 1e-8;
            }
        }
        for (const auto *yb : {&res.yu[k], &res.yx[k]})
        {
            for (int i = 0; i < yb->size(); ++i)
            {
                _bound_multiplier_max =
                    std::max(_bound_multiplier_max, std::abs((*yb)[i]));
                ++rows;
                active += std::abs((*yb)[i]) > 1e-8;
            }
        }
        // the violation an elastic step leaves (L1, at the scale of the
        // constraint violation), then the soft penalty predicted at the full
        // step, minus its current value
        const int nel = int(s.soft.size()) - nsoft_rows[k];
        for (int i = 0; i < nel; ++i)
        {
            _elastic_residual +=
                (std::max(0.0, res.sl[k][i]) + std::max(0.0, res.su[k][i])) / _N;
        }
        double predicted = 0;
        for (std::size_t i = nel; i < s.soft.size(); ++i)
        {
            const double sl = std::max(0.0, res.sl[k][i]);
            const double su = std::max(0.0, res.su[k][i]);
            predicted += s.zl[i] * (sl + su) + .5 * s.Zl[i] * (sl * sl + su * su);
        }
        _soft_penalty_change += predicted - soft_now[k];
    }
    _ocp_qp_info.rows = rows;
    _ocp_qp_info.active_rows = active;
    _ocp_qp_info.elastic += elastic;
    return true;
}
