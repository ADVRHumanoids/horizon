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

    _ocp_qp_neq_rows = neq_rows;

    const auto started = std::chrono::steady_clock::now();
    // results keep their storage between iterations
    auto &res = _ocp_qp_result;
    try
    {
        bool reduced = false;
        if (_ocp_qp_eliminate)
        {
            TIC(ocp_qp_eliminate);
            reduced = ocp_qp_eliminate();
        }
        if (reduced)
        {
            auto &small = _ocp_qp_reduced_result;
            {
                TIC(ocp_qp_backend);
                _ocp_qp_solver->solve(_ocp_qp_reduced, small);
            }
            TIC(ocp_qp_recover);
            ocp_qp_recover(small, res);
        }
        else
        {
            TIC(ocp_qp_backend);
            _ocp_qp_solver->solve(_ocp_qp, res);
        }
    }
    catch (const std::exception &e)
    {
        res = ilqr::OcpQpResult();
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

// ---------------------------------------------------------------------------
// Equality elimination
//
// The Riccati pass never factors an equality row into the value function: it
// carries the rows backwards (constraint to go), and at each stage satisfies
// with the input the part its input block can (a QR of that block), sending
// the rest to the previous stage through the dynamics. That split needs only
// the dynamics and the rows, not the value function, so it can run before
// the QP. Here it removes the equality rows from the HPIPM problem: at each
// stage the rows the input satisfies fix some input components (column
// pivoting chooses them) as functions of the state and the free inputs,
//   du = Kx dx + kk + Z w,
// and at node 0 the rows left over fix state components,
//   dx0 = px + Tx v.
// HPIPM solves for (v, w); bounds on eliminated components become general
// rows. An interior point treats an equality row as two inequalities with
// coinciding bounds, whose barrier terms make its factorization
// ill-conditioned (HPIPM then falls back to an LQ factorization and
// iterative refinement); without them each iteration is about twice as
// cheap.
// ---------------------------------------------------------------------------
namespace
{
// Column-pivoted QR of the m x n block M (threshold as in the Riccati pass)
// into storage kept between iterations: M P = Q [R11 R12; 0 0], with Q
// (m x m) and the pivoted columns split into basic (the first rank) and
// free ones. Returns the rank.
int pivoted_qr(Eigen::ColPivHouseholderQR<Eigen::MatrixXd> &qr,
               const Eigen::MatrixXd &M, double threshold, Eigen::MatrixXd &Q,
               Eigen::VectorXd &work, std::vector<int> &basic,
               std::vector<int> &free)
{
    const int m = M.rows(), n = M.cols();
    basic.clear();
    free.clear();
    if (m == 0 || n == 0)
    {
        Q.setIdentity(m, m);
        for (int j = 0; j < n; ++j)
            free.push_back(j);
        return 0;
    }
    qr.setThreshold(threshold);
    qr.compute(M);
    const int rank = qr.maxPivot() < threshold ? 0 : int(qr.rank());
    Q.resize(m, m);
    work.resize(m);
    qr.householderQ().evalTo(Q, work);
    const auto &perm = qr.colsPermutation().indices();
    for (int j = 0; j < n; ++j)
    {
        (j < rank ? basic : free).push_back(perm[j]);
    }
    return rank;
}
// The affine solutions of M z = rhs (M of the QR above, the rows of Q1' M
// full rank): z_B = R11^-1 (Q1' rhs - R12 z_N), as z = Z w + G rhs.
void basis_map(const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> &qr,
               int rank, const Eigen::MatrixXd &Q,
               const std::vector<int> &basic, const std::vector<int> &free,
               int n, Eigen::MatrixXd &Z, Eigen::MatrixXd &G,
               Eigen::MatrixXd &ZB, Eigen::MatrixXd &GB)
{
    const int r = rank, f = n - r;
    Z.setZero(n, f);
    G.setZero(n, Q.rows());
    for (int j = 0; j < f; ++j)
        Z(free[j], j) = 1;
    if (r == 0)
    {
        return;
    }
    const auto R11 =
        qr.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>();
    ZB = -qr.matrixQR().block(0, r, r, f);
    R11.solveInPlace(ZB);
    GB = Q.leftCols(r).transpose();
    R11.solveInPlace(GB);
    for (int i = 0; i < r; ++i)
    {
        Z.row(basic[i]) = ZB.row(i);
        G.row(basic[i]) = GB.row(i);
    }
}
} // namespace

bool IterativeLQR::ocp_qp_eliminate()
{
    const auto &stages = _ocp_qp.stages;
    _ocp_qp_elim.resize(_N + 1);
    const double tiny = 1e-16;

    // rows to eliminate at all?
    bool any = false;
    for (int k = 0; k <= _N && !any; ++k)
    {
        const auto &s = stages[k];
        any = _ocp_qp_neq_rows[k] > 0;
        for (std::size_t i = 0; i < s.idxbu.size() && !any; ++i)
            any = s.lbu[i] == s.ubu[i];
    }
    if (!any)
    {
        return false;
    }

    // Backward: the rows of each stage, split into the part the input
    // satisfies and the rows sent back. All storage is per stage and kept
    // between iterations, where the sizes mostly repeat.
    TIC(ocp_qp_elim_backward);
    for (int k = _N; k >= 0; --k)
    {
        const auto &s = stages[k];
        auto &el = _ocp_qp_elim[k];
        const int nx = s.nx(), nu = s.nu(), neq = _ocp_qp_neq_rows[k];
        el.eq_boxes.clear();
        for (std::size_t i = 0; i < s.idxbu.size(); ++i)
            if (s.lbu[i] == s.ubu[i])
                el.eq_boxes.push_back(i);
        const int n_in = k < _N ? _ocp_qp_elim[k + 1].Cout.rows() : 0;
        const int m = n_in + neq + int(el.eq_boxes.size());
        el.n_in = n_in;
        el.n_eq_rows = neq;
        el.C.setZero(m, nx);
        el.D.setZero(m, nu);
        el.e.resize(m);
        if (n_in > 0)
        {
            // C' dx' = e' with dx' = A dx + B du + b
            const auto &next = _ocp_qp_elim[k + 1];
            el.C.topRows(n_in).noalias() = next.Cout * s.A;
            el.D.topRows(n_in).noalias() = next.Cout * s.B;
            el.e.head(n_in) = next.eout;
            el.e.head(n_in).noalias() -= next.Cout * s.b;
        }
        if (neq > 0)
        {
            el.C.middleRows(n_in, neq) = s.C.topRows(neq);
            if (nu > 0)
                el.D.middleRows(n_in, neq) = s.D.topRows(neq);
            el.e.segment(n_in, neq) = s.lg.head(neq);
        }
        for (std::size_t i = 0; i < el.eq_boxes.size(); ++i)
        {
            const int b = el.eq_boxes[i];
            el.D(n_in + neq + i, s.idxbu[b]) = 1;
            el.e(n_in + neq + i) = s.lbu[b];
        }

        el.pruned.clear();
        el.decomposed.clear();
        for (int i = 0; i < m; ++i)
        {
            (nu > 0 && el.D.row(i).lpNorm<Eigen::Infinity>() != 0
                 ? el.decomposed
                 : el.pruned)
                .push_back(i);
        }
        const int nd = el.decomposed.size();
        el.Cd.resize(nd, nx);
        el.Dd.resize(nd, nu);
        el.ed.resize(nd);
        for (int i = 0; i < nd; ++i)
        {
            el.Cd.row(i) = el.C.row(el.decomposed[i]);
            el.Dd.row(i) = el.D.row(el.decomposed[i]);
            el.ed[i] = el.e[el.decomposed[i]];
        }
        el.rank = pivoted_qr(el.qr, el.Dd, _svd_threshold, el.Q, el.qr_work,
                             el.basic, el.free);
        const int r = el.rank;
        const auto Q1 = el.Q.leftCols(r);
        const auto Q2 = el.Q.rightCols(nd - r);
        el.Df.noalias() = Q1.transpose() * el.Dd;
        el.CfT.noalias() = el.Cd.transpose() * Q1;

        // input substitution: du = Kx dx + kk + Z w
        basis_map(el.qr, r, el.Q, el.basic, el.free, nu, el.Z, el.G, el.ZB,
                  el.GB);
        el.Kx.noalias() = -el.G * el.Cd;
        el.kk.noalias() = el.G * el.ed;

        // rows sent back: the pruned ones, then the null part of Q
        const int np = el.pruned.size(), nback = np + (nd - r);
        el.Cb.resize(nback, nx);
        el.eb.resize(nback);
        el.source.resize(nback);
        for (int i = 0; i < np; ++i)
        {
            el.Cb.row(i) = el.C.row(el.pruned[i]);
            el.eb[i] = el.e[el.pruned[i]];
            el.source[i] = el.pruned[i];
        }
        if (nd - r > 0)
        {
            el.Cb.bottomRows(nd - r).noalias() = Q2.transpose() * el.Cd;
            el.eb.tail(nd - r).noalias() = Q2.transpose() * el.ed;
            for (int j = 0; j < nd - r; ++j)
                el.source[np + j] = -1 - j;
        }
        // 0 dx = 0: linearly dependent rows, dropped
        el.keep.clear();
        for (int i = 0; i < nback; ++i)
        {
            if (el.Cb.row(i).lpNorm<Eigen::Infinity>() >= tiny ||
                std::abs(el.eb[i]) >= tiny)
            {
                el.keep.push_back(i);
            }
        }
        const int nout = el.keep.size();
        el.Cout.resize(nout, nx);
        el.eout.resize(nout);
        el.out_source.resize(nout);
        for (int i = 0; i < nout; ++i)
        {
            el.Cout.row(i) = el.Cb.row(el.keep[i]);
            el.eout[i] = el.eb[el.keep[i]];
            el.out_source[i] = el.source[el.keep[i]];
        }

        // node 0: the rows sent back fix state components
        el.identity_x = true;
        if (k == 0 && nout > 0)
        {
            const int rx = pivoted_qr(el.qr_x, el.Cout, _svd_threshold,
                                      el.Qx, el.qr_work, el.basic_x,
                                      el.free_x);
            basis_map(el.qr_x, rx, el.Qx, el.basic_x, el.free_x, nx, el.Tx,
                      el.Gx, el.ZB, el.GB);
            el.px.noalias() = el.Gx * el.eout;
            el.identity_x = false;
            // rows the state cannot satisfy: linearized constraints the
            // step leaves violated (as the Riccati pass warns)
            el.residual = -el.eout;
            el.residual.noalias() += el.Cout * el.px;
            if (_verbose && el.residual.lpNorm<Eigen::Infinity>() > 1e-8)
            {
                std::cout << "[ilqr] OCP QP elimination: " << nout - rx
                          << " linearized equality rows not satisfiable at "
                             "node 0, residual "
                          << el.residual.lpNorm<Eigen::Infinity>() << "\n";
            }
        }
        if (el.identity_x)
        {
            el.Ku = el.Kx;
            el.ku = el.kk;
        }
        else
        {
            el.Ku.noalias() = el.Kx * el.Tx;
            el.ku = el.kk;
            el.ku.noalias() += el.Kx * el.px;
        }

        // the inputs that stay HPIPM inputs, and what happens to the boxes
        el.w_of_u.assign(nu, -1);
        for (std::size_t j = 0; j < el.free.size(); ++j)
            el.w_of_u[el.free[j]] = j;
        el.u_rows.clear();
        el.u_boxes.clear();
        for (std::size_t i = 0; i < s.idxbu.size(); ++i)
        {
            if (s.lbu[i] == s.ubu[i])
                continue; // satisfied by the elimination
            (el.w_of_u[s.idxbu[i]] >= 0 ? el.u_boxes : el.u_rows).push_back(i);
        }
        el.x_rows.clear();
        if (!el.identity_x && el.Tx.cols() > 0)
        {
            for (std::size_t i = 0; i < s.idxbx.size(); ++i)
                el.x_rows.push_back(i);
        }
    }
    TOC(ocp_qp_elim_backward);

    // the reduced stages, in (v, w): x = Tx v + px (node 0 only),
    // u = Ku v + ku + Z w
    TIC(ocp_qp_elim_reduce);
    _ocp_qp_reduced.stages.resize(_N + 1);
    auto reduce = [&](int k)
    {
        const auto &s = stages[k];
        auto &el = _ocp_qp_elim[k];
        auto &t = _ocp_qp_reduced.stages[k];
        const int nx = s.nx(), nu = s.nu(), neq = _ocp_qp_neq_rows[k];
        const bool ix = el.identity_x;
        const int nv = ix ? nx : el.Tx.cols(), nw = el.Z.cols();
        // cost: the state block (Tx' Q Tx, Tx' (q + Q px))
        el.qx = s.q;
        if (ix)
        {
            t.Q = s.Q;
        }
        else
        {
            el.QT.noalias() = s.Q * el.Tx;
            t.Q.noalias() = el.Tx.transpose() * el.QT;
            el.qx.noalias() += s.Q * el.px;
        }
        if (k < _N)
        {
            el.RKu.noalias() = s.R * el.Ku;
            if (ix)
                el.ST = s.S;
            else
                el.ST.noalias() = s.S * el.Tx; // nu x nv
            el.ru = s.r;
            el.ru.noalias() += s.R * el.ku;
            if (!ix)
                el.ru.noalias() += s.S * el.px;
            el.qx.noalias() += s.S.transpose() * el.ku;
            el.KST.noalias() = el.Ku.transpose() * el.ST;
            el.RZ.noalias() = s.R * el.Z;
            t.R.noalias() = el.Z.transpose() * el.RZ;
            el.ST += el.RKu;
            t.S.noalias() = el.Z.transpose() * el.ST;
            t.r.noalias() = el.Z.transpose() * el.ru;
            t.Q.noalias() += el.Ku.transpose() * el.RKu;
            t.Q += el.KST + el.KST.transpose();
            if (ix)
                t.q = el.qx;
            else
                t.q.noalias() = el.Tx.transpose() * el.qx;
            t.q.noalias() += el.Ku.transpose() * el.ru;
            // dynamics
            if (ix)
                t.A = s.A;
            else
                t.A.noalias() = s.A * el.Tx;
            t.A.noalias() += s.B * el.Ku;
            t.B.noalias() = s.B * el.Z;
            t.b = s.b;
            t.b.noalias() += s.B * el.ku;
            if (!ix)
                t.b.noalias() += s.A * el.px;
        }
        else
        {
            if (ix)
                t.q = el.qx;
            else
                t.q.noalias() = el.Tx.transpose() * el.qx;
            t.R.resize(0, 0);
            t.S.resize(0, nv);
            t.r.resize(0);
            t.A.resize(0, nv);
            t.B.resize(0, 0);
            t.b.resize(0);
        }
        // general rows: the inequality rows, then boxes turned into rows
        const int ng0 = s.ng() - neq;
        const int ng = ng0 + int(el.x_rows.size() + el.u_rows.size());
        t.C.setZero(ng, nv);
        t.D.setZero(ng, nw);
        t.lg.resize(ng);
        t.ug.resize(ng);
        if (ng0 > 0)
        {
            const auto Cg = s.C.bottomRows(ng0);
            el.shift.setZero(ng0);
            if (ix)
            {
                t.C.topRows(ng0) = Cg;
            }
            else
            {
                t.C.topRows(ng0).noalias() = Cg * el.Tx;
                el.shift.noalias() += Cg * el.px;
            }
            if (nu > 0)
            {
                const auto Dg = s.D.bottomRows(ng0);
                t.C.topRows(ng0).noalias() += Dg * el.Ku;
                t.D.topRows(ng0).noalias() = Dg * el.Z;
                el.shift.noalias() += Dg * el.ku;
            }
            t.lg.head(ng0) = s.lg.tail(ng0) - el.shift;
            t.ug.head(ng0) = s.ug.tail(ng0) - el.shift;
        }
        int row = ng0;
        for (int i : el.x_rows)
        {
            const int j = s.idxbx[i];
            t.C.row(row) = el.Tx.row(j);
            t.lg[row] = s.lbx[i] - el.px[j];
            t.ug[row] = s.ubx[i] - el.px[j];
            ++row;
        }
        for (int i : el.u_rows)
        {
            const int j = s.idxbu[i];
            t.C.row(row) = el.Ku.row(j);
            t.D.row(row) = el.Z.row(j);
            t.lg[row] = s.lbu[i] - el.ku[j];
            t.ug[row] = s.ubu[i] - el.ku[j];
            ++row;
        }
        // boxes
        if (ix)
        {
            t.idxbx = s.idxbx;
            t.lbx = s.lbx;
            t.ubx = s.ubx;
        }
        else
        {
            t.idxbx.clear();
            t.lbx.resize(0);
            t.ubx.resize(0);
        }
        t.idxbu.clear();
        t.lbu.resize(el.u_boxes.size());
        t.ubu.resize(el.u_boxes.size());
        for (std::size_t i = 0; i < el.u_boxes.size(); ++i)
        {
            const int b = el.u_boxes[i];
            t.idxbu.push_back(el.w_of_u[s.idxbu[b]]);
            t.lbu[i] = s.lbu[b];
            t.ubu[i] = s.ubu[b];
        }
        // slacks: the same rows, without the equality rows before them
        t.soft.resize(s.soft.size());
        for (std::size_t i = 0; i < s.soft.size(); ++i)
            t.soft[i] = s.soft[i] - neq;
        t.Zl = s.Zl;
        t.Zu = s.Zu;
        t.zl = s.zl;
        t.zu = s.zu;
    };
    parallel_for_nodes(reduce, [&]() { reduce(_N); });
    TOC(ocp_qp_elim_reduce);
    return true;
}

void IterativeLQR::ocp_qp_recover(const ilqr::OcpQpResult &red,
                                  ilqr::OcpQpResult &full)
{
    // full keeps its storage between iterations
    full.solved = red.solved;
    full.status = red.status;
    full.message = red.message;
    full.iterations = red.iterations;
    full.max_residual = red.max_residual;
    full.seconds_allocate = red.seconds_allocate;
    full.seconds_fill = red.seconds_fill;
    full.seconds_ipm = red.seconds_ipm;
    full.seconds_extract = red.seconds_extract;
    full.allocated = red.allocated;
    if (red.x.size() != std::size_t(_N + 1))
    {
        full.x.clear();
        return;
    }
    const auto &stages = _ocp_qp.stages;
    full.x.resize(_N + 1);
    full.u.resize(_N + 1);
    full.pi.resize(_N);
    full.y.resize(_N + 1);
    full.yx.resize(_N + 1);
    full.yu.resize(_N + 1);
    full.sl.resize(_N + 1);
    full.su.resize(_N + 1);

    // primal step and the multipliers of the rows HPIPM saw
    for (int k = 0; k <= _N; ++k)
    {
        const auto &s = stages[k];
        const auto &el = _ocp_qp_elim[k];
        const int neq = _ocp_qp_neq_rows[k];
        const auto &v = red.x[k];
        if (el.identity_x)
        {
            full.x[k] = v;
        }
        else
        {
            full.x[k] = el.px;
            full.x[k].noalias() += el.Tx * v;
        }
        full.u[k].resize(s.nu());
        if (s.nu() > 0)
        {
            full.u[k] = el.ku;
            full.u[k].noalias() += el.Ku * v;
            full.u[k].noalias() += el.Z * red.u[k];
        }
        if (k < _N)
            full.pi[k] = red.pi[k];
        full.y[k].setZero(s.ng());
        const int ng0 = s.ng() - neq;
        full.y[k].tail(ng0) = red.y[k].head(ng0);
        if (el.identity_x)
            full.yx[k] = red.yx[k];
        else
            full.yx[k].setZero(s.idxbx.size());
        int row = ng0;
        for (int i : el.x_rows)
            full.yx[k][i] = red.y[k][row++];
        full.yu[k].setZero(s.idxbu.size());
        for (int i : el.u_rows)
            full.yu[k][i] = red.y[k][row++];
        for (std::size_t i = 0; i < el.u_boxes.size(); ++i)
            full.yu[k][el.u_boxes[i]] = red.yu[k][i];
        full.sl[k] = red.sl[k];
        full.su[k] = red.su[k];
    }

    // Multipliers of the eliminated rows, forward. Stage k's rows are
    // lambda_k = [incoming (rows of k+1) | equality rows | equality boxes];
    // its eliminated part from the input stationarity, its rows sent back
    // from the stage before (node 0: from the state stationarity).
    for (int k = 0; k <= _N; ++k)
    {
        const auto &s = stages[k];
        auto &el = _ocp_qp_elim[k];
        const int m = el.C.rows(), nd = el.decomposed.size(), r = el.rank;
        const int neq = el.n_eq_rows, ng0 = s.ng() - neq;
        el.muF.resize(r);
        if (r > 0)
        {
            // g = R du + S dx + r + B' pi + D' y + yu without the eliminated
            // rows; their part is Df' muF with Df P = [R11 R12], so the
            // basic components give R11' muF = -g_B (the rest holds at the
            // reduced optimum)
            el.g = s.r;
            el.g.noalias() += s.R * full.u[k];
            el.g.noalias() += s.S * full.x[k];
            el.g.noalias() += s.B.transpose() * red.pi[k];
            if (ng0 > 0)
                el.g.noalias() +=
                    s.D.bottomRows(ng0).transpose() * full.y[k].tail(ng0);
            for (std::size_t i = 0; i < s.idxbu.size(); ++i)
                el.g[s.idxbu[i]] += full.yu[k][i];
            for (int i = 0; i < r; ++i)
                el.muF[i] = -el.g[el.basic[i]];
            el.qr.matrixQR()
                .topLeftCorner(r, r)
                .triangularView<Eigen::Upper>()
                .transpose()
                .solveInPlace(el.muF);
        }
        if (k == 0)
        {
            // state stationarity at node 0: Q dx + S' du + q + A' pi + C' y
            // + yx + (eliminated rows) + Cout' mu = 0
            el.back.setZero(el.Cout.rows());
            if (el.Cout.rows() > 0)
            {
                el.g = s.q;
                el.g.noalias() += s.Q * full.x[0];
                if (s.nu() > 0)
                {
                    el.g.noalias() += s.S.transpose() * full.u[0];
                    el.g.noalias() += s.A.transpose() * red.pi[0];
                }
                if (ng0 > 0)
                    el.g.noalias() +=
                        s.C.bottomRows(ng0).transpose() * full.y[0].tail(ng0);
                for (std::size_t i = 0; i < s.idxbx.size(); ++i)
                    el.g[s.idxbx[i]] += full.yx[0][i];
                if (r > 0)
                    el.g.noalias() += el.CfT * el.muF;
                // least squares: the rows may be dependent (once per QP)
                el.cod.compute(el.Cout.transpose());
                el.back = el.cod.solve(-el.g);
            }
        }
        // el.back: the multipliers of this stage's rows sent back
        el.lambda.setZero(m);
        el.mu_dec.setZero(nd);
        if (r > 0)
            el.mu_dec.noalias() += el.Q.leftCols(r) * el.muF;
        for (std::size_t i = 0; i < el.out_source.size(); ++i)
        {
            const int src = el.out_source[i];
            if (src >= 0)
                el.lambda[src] += el.back[i];
            else
                el.mu_dec += el.Q.col(r + (-1 - src)) * el.back[i];
        }
        for (int i = 0; i < nd; ++i)
            el.lambda[el.decomposed[i]] += el.mu_dec[i];
        // equality rows and boxes of this stage
        full.y[k].head(neq) = el.lambda.segment(el.n_in, neq);
        for (std::size_t i = 0; i < el.eq_boxes.size(); ++i)
            full.yu[k][el.eq_boxes[i]] = el.lambda[el.n_in + neq + i];
        if (k < _N)
        {
            // the incoming rows are the rows stage k+1 sent back; as rows
            // of x_{k+1} they move the dynamics multiplier
            auto &next = _ocp_qp_elim[k + 1];
            next.back = el.lambda.head(el.n_in);
            full.pi[k].noalias() += next.Cout.transpose() * next.back;
        }
    }
}
