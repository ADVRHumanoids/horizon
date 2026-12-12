#include "ilqr/ilqr_impl.h"

#include <chrono>

struct HessianIndefinite : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

void IterativeLQR::backward_pass()
{
    // Retry with increased regularization until the Hessians are positive
    // definite. A loop, not recursion: in RTI mode the regularization restarts
    // at its limit, so nonfinite derivatives would otherwise recurse forever.
    while (!backward_pass_attempt())
    {
    }
}

bool IterativeLQR::backward_pass_attempt()
{
    _bound_multiplier_max = 0;
    TIC(backward_pass);

    // initialize backward recursion from final cost..
    _value.back().S = _cost.back().Q();
    _value.back().s = _cost.back().q();

    add_constraint_gn(_N, _value.back().S, nullptr, nullptr, _value.back().s,
                      nullptr);

    // regularize final cost
    _value.back().S.diagonal().array() += _hxx_reg;
    if (_globalization != "legacy")
    {
        _value.back().S.diagonal().array() +=
            _damping * _global_xdiag.col(_N).array();
    }

    // ..and initialize constraints and bounds
    _constraint_to_go->set(_constraint.back());

    if (_log)
    {
        std::cout << "n_constr[" << _N << "] = " << _constraint_to_go->dim()
                  << " (before bounds)\n";
    }

    add_bound_constraint(_N);

    if (_log)
    {
        std::cout << "n_constr[" << _N << "] = " << _constraint_to_go->dim()
                  << "\n";
    }

    // backward pass
    int i = _N - 1;
    while (i >= 0)
    {
        try
        {
            backward_pass_iter(i);
            --i;
        }
        catch (HessianIndefinite &)
        {
            if (_globalization != "legacy")
            {
                throw;
            }
            if (!increase_regularization())
            {
                throw ilqr::RegularizationLimit(
                    "iLQR regularization limit reached in the backward pass");
            }
            if (_verbose)
            {
                std::cout << "increasing reg at k = " << i
                          << ", hxx_reg = " << _hxx_reg << "\n";
            }
            // retry with increased reg
            return false;
        }
    }

    // compute dx[0]
    optimize_initial_state();

    // here we should've treated all constraints
    if (_constraint_to_go->dim() > 0)
    {
        // some of them could be infeasible unless the initial
        // satisfies them already, let's check the residual
        // from the computed dx[0]
        Eigen::VectorXd residual;
        residual =
            _constraint_to_go->C() * _bp_res[0].dx + _constraint_to_go->h();

        // infeasible warning
        if (residual.lpNorm<1>() > 1e-8)
        {

            std::cout
                << "warn at k = 0: " << _constraint_to_go->dim()
                << " linearized constraints not satified, residual inf-norm is "
                << residual.lpNorm<Eigen::Infinity>() << "\n";

            if (_log)
            {
                std::cout << "C = \n"
                          << _constraint_to_go->C().format(2) << "\n"
                          << "h = "
                          << _constraint_to_go->h().transpose().format(2)
                          << "\n";
            }
        }
    }

    // compute newton step
    TIC(backward_pass_newton_step);
    _dx.col(0) = _bp_res[0].dx;

    for (int i = 0; i < _N; i++)
    {
        _du.col(i).noalias() = _bp_res[i].Lu * _dx.col(i) + _bp_res[i].lu;
        _dx.col(i + 1).noalias() =
            _dyn[i].A() * _dx.col(i) + _dyn[i].B() * _du.col(i) + _dyn[i].d;
    }

    // Reverse the constraint row transformations in forward time. A local
    // KKT multiplier is affine in dx and lives in the feasible basis; rows
    // deferred to earlier stages contribute through their propagated duals.
    Eigen::VectorXd incoming = fixed_initial_state()
        ? Eigen::VectorXd::Zero(_bp_res[0].propagated_map.rows()).eval()
        : _bp_res[0].dx_lam;
    for (int i = 0; i < _N; ++i)
    {
        const auto &res = _bp_res[i];
        Eigen::VectorXd dual =
            res.feasible_map.transpose() * (res.glam + res.Gx * _dx.col(i)) +
            res.propagated_map.transpose() * incoming;
        const int next_size = res.next_constraint_C.rows();
        incoming = dual.head(next_size);
        _lam_g[i] = dual.segment(next_size, _constraint[i].size());
        const int bound_size = dual.size() - next_size - _constraint[i].size();
        if (bound_size)
        {
            _bound_multiplier_max =
                std::max(_bound_multiplier_max,
                         dual.tail(bound_size).cwiseAbs().maxCoeff());
        }

        // Dynamics use A dx_i + B du_i + d - dx_{i+1} = 0, so lam_x[i]
        // is the constrained value gradient at i+1, including deferred rows.
        _lam_x.col(i) = _value[i + 1].s + _value[i + 1].S * _dx.col(i + 1) +
            res.next_constraint_C.transpose() * incoming;
    }
    _lam_g[_N] = incoming.head(_constraint[_N].size());
    if (incoming.size() > _constraint[_N].size())
    {
        _bound_multiplier_max =
            std::max(_bound_multiplier_max,
                     incoming.tail(incoming.size() - _constraint[_N].size())
                         .cwiseAbs()
                         .maxCoeff());
    }
    return true;
}

void IterativeLQR::add_constraint_gn(int k, Eigen::MatrixXd &Hxx,
                                     Eigen::MatrixXd *Huu, Eigen::MatrixXd *Hux,
                                     Eigen::VectorXd &hx,
                                     Eigen::VectorXd *hu) const
{
    const auto &constraint = _constraint[k];
    if (_constraint_gn_weight <= 0 || !constraint.is_valid() ||
        constraint.size() == 0)
    {
        return;
    }
    const double rho = _constraint_gn_weight;
    const auto &C = constraint.C();
    Hxx.noalias() += rho * C.transpose() * C;
    if (_constraint_gn_gradient)
    {
        hx.noalias() += rho * C.transpose() * constraint.h();
    }
    if (!Huu)
    {
        return;
    }
    const auto &D = constraint.D();
    Huu->noalias() += rho * D.transpose() * D;
    Hux->noalias() += rho * D.transpose() * C;
    if (_constraint_gn_gradient)
    {
        hu->noalias() += rho * D.transpose() * constraint.h();
    }
}

void IterativeLQR::prepare_sparse_dynamics(int i)
{
    auto &tmp = _tmp[i];
    tmp.sparse_A = tmp.sparse_B = false;
    if (!_sparse_dynamics)
    {
        return;
    }
    // Sparse products pay off below ~25% density; denser stays dense.
    auto view = [](const auto &M, Eigen::SparseMatrix<double> &S)
    {
        const Eigen::Index nonzeros = (M.array() != 0.0).count();
        if (M.size() == 0 || 4 * nonzeros > M.size())
        {
            return false;
        }
        S = M.sparseView(1.0, 0.0); // drop exact zeros only
        return true;
    };
    tmp.sparse_A = view(_dyn[i].A(), tmp.A_sparse);
    tmp.sparse_B = view(_dyn[i].B(), tmp.B_sparse);
}

void IterativeLQR::backward_pass_iter(int i)
{
    TIC(backward_pass_inner);

    prepare_sparse_dynamics(i);

    // constraint handling
    // this will filter out any constraint that can't be
    // fullfilled with the current u_k, and needs to be
    // propagated to the previous time step
    auto constr_feas = handle_constraints(i);

    // num of feasible constraints
    const int nc = constr_feas.h.size();

    // intermediate cost
    const auto &cost = _cost[i];
    const auto r = cost.r();
    const auto q = cost.q();
    const auto &Q = cost.Q();
    const auto &R = cost.R();
    const auto &P = cost.P();

    // dynamics
    const auto &dyn = _dyn[i];
    const auto &A = dyn.A();
    const auto &B = dyn.B();
    const auto &d = dyn.d;

    // ..value function
    auto &value_next = _value[i + 1];
    auto &Snext = value_next.S;
    const auto &snext = value_next.s;

    THROW_NAN(Snext);
    THROW_NAN(snext);

    // ..workspace
    auto &tmp = _tmp[i];
    auto &K = tmp.kkt;
    auto &kx0 = tmp.kx0;
    auto &u_lam = tmp.u_lam;

    // components of next node's value function
    TIC(form_value_fn_inner);
    tmp.s_plus_S_d.noalias() = snext + Snext * d;
    if (tmp.sparse_A)
    {
        const auto &As = tmp.A_sparse;
        tmp.S_A.noalias() = Snext * As;
        tmp.hx = q;
        tmp.hx.noalias() += As.transpose() * tmp.s_plus_S_d;
        tmp.Hxx = Q;
        tmp.Hxx.noalias() += As.transpose() * tmp.S_A;
    }
    else
    {
        tmp.S_A.noalias() = Snext * A;
        tmp.hx.noalias() = q + A.transpose() * tmp.s_plus_S_d;
        tmp.Hxx.noalias() = Q + A.transpose() * tmp.S_A;
    }
    tmp.Hxx.diagonal().array() += _hxx_reg;
    if (_globalization != "legacy")
    {
        tmp.Hxx.diagonal().array() += _damping * _global_xdiag.col(i).array();
    }

    // remaining components of next node's value function
    if (tmp.sparse_B)
    {
        const auto &Bs = tmp.B_sparse;
        tmp.hu = r;
        tmp.hu.noalias() += Bs.transpose() * tmp.s_plus_S_d;
        tmp.S_B.noalias() = Snext * Bs;
        tmp.Huu = R;
        tmp.Huu.noalias() += Bs.transpose() * tmp.S_B;
        tmp.Hux = P;
        tmp.Hux.noalias() += Bs.transpose() * tmp.S_A;
    }
    else
    {
        tmp.hu.noalias() = r + B.transpose() * tmp.s_plus_S_d;
        tmp.Huu.noalias() = R + B.transpose() * Snext * B;
        tmp.Hux.noalias() = P + B.transpose() * tmp.S_A;
    }
    tmp.Huu.diagonal().array() += _huu_reg;
    if (_globalization != "legacy")
    {
        tmp.Huu.diagonal().array() += _damping * _global_udiag.col(i).array();
    }
    add_constraint_gn(i, tmp.Hxx, &tmp.Huu, &tmp.Hux, tmp.hx, &tmp.hu);
    TOC(form_value_fn_inner);

    // print
    if (_log)
    {
        Eigen::MatrixXd H(_nu + _nx, _nu + _nx);
        H << tmp.Hxx, tmp.Hux.transpose(), tmp.Hux, tmp.Huu;
        Eigen::VectorXd eigH = H.eigenvalues().real();
        std::cout << "eig(H[" << i << "]) in [" << eigH.minCoeff() << ", "
                  << eigH.maxCoeff() << "] \n";

        std::cout << "H symmetry error = "
                  << (H - H.transpose()).lpNorm<Eigen::Infinity>() << "\n";

        Eigen::MatrixXd V(_nu + _nx, _nu + _nx);
        V << Q, P.transpose(), P, R;
        Eigen::VectorXd eigV = V.eigenvalues().real();
        std::cout << "eig(V[" << i << "]) in [" << eigV.minCoeff() << ", "
                  << eigV.maxCoeff() << "] \n";

        std::cout << "V symmetry error = "
                  << (V - V.transpose()).lpNorm<Eigen::Infinity>() << "\n";

        Eigen::VectorXd eigS = Snext.eigenvalues().real();
        std::cout << "eig(S[" << i + 1 << "]) in [" << eigS.minCoeff() << ", "
                  << eigS.maxCoeff() << "] \n";

        Eigen::VectorXd eigHuu = tmp.Huu.eigenvalues().real();
        std::cout << "eig(Huu[" << i << "]) in [" << eigHuu.minCoeff() << ", "
                  << eigHuu.maxCoeff() << "] \n";
    }

    // todo: second-order terms from dynamics

    // form kkt matrix
    TIC(form_kkt_inner);
    K.setZero(nc + _nu, nc + _nu);
    K.topLeftCorner(_nu, _nu) = tmp.Huu;
    K.topRightCorner(_nu, nc) = constr_feas.D.transpose();
    K.bottomLeftCorner(nc, _nu) = constr_feas.D;
    K.bottomRightCorner(nc, nc).diagonal().array() -= _kkt_reg;

    kx0.resize(_nu + nc, _nx + 1);
    kx0.leftCols(_nx) << -tmp.Hux, -constr_feas.C;
    kx0.col(_nx) << -tmp.hu, -constr_feas.h;
    TOC(form_kkt_inner);

    // solve kkt equation
    TIC(solve_kkt_inner);
    THROW_NAN(K);
    THROW_NAN(kx0);
    switch (_kkt_decomp_type)
    {
    case Lu:
        tmp.lu.compute(K);
        u_lam = tmp.lu.solve(kx0);
        break;

    case Qr:
        tmp.qr.compute(K);
        u_lam = tmp.qr.solve(kx0);
        break;

    case Ldlt:
        tmp.ldlt.compute(K);
        u_lam = tmp.ldlt.solve(kx0);
        break;

    case ReducedHessian:
        //            auto R11 = tmp.cqr.matrixR().topLeftCorner(nc,
        //            nc).triangularView<Eigen::Upper>(); auto R12 =
        //            tmp.cqr.matrixR().topRightCorner(nc, _nu - nc);
        //            Eigen::VectorXd R11inv_h = R11.solve(constr_feas.h);
        //            Eigen::MatrixXd R11inv_C = R11.solve(constr_feas.C);
        //            Eigen::MatrixXd M = -R11.solve(R12);
        //            Eigen::MatrixXd Hzz =
        //            tmp.codP.transpose()*tmp.Huu*tmp.codP; auto& P = tmp.codP;
        //            auto H11 = Hzz.topLeftCorner(nc, nc);
        //            auto H12 = Hzz.topRightCorner(nc, _nu - nc);
        //            auto H22 = Hzz.bottomLeftCorner(_nu - nc,_nu - nc);
        //            Eigen::MatrixXd Hred = H22 + M.transpose()*H11*M +
        //                    M*H12 + H12.transpose()*M.transpose();
        //            Eigen::LLT<Eigen::MatrixXd> llt;
        //            llt.compute(Hred);
        //            Eigen::MatrixXd I_MT; // [I M^T]
        //            Eigen::VectorXd red_grad_0 = I_MT * (P.transpose()*tmp.hu)
        //            -
        //                    (H12 + H11*M).transpose()*R11inv_h;
        //            Eigen::MatrixXd red_grad_x = I_MT *
        //            (P.transpose()*tmp.Hux)  -
        //                    (H12 + H11*M).transpose()*R11inv_C;
        //            llt.solveInPlace(red_grad_0);
        //            llt.solveInPlace(red_grad_x);
        break;

    default:
        throw std::invalid_argument(
            "kkt decomposition supports only qr, lu, or ldlt");
    }

    if (_log)
    {
        std::cout << "kkt_err[" << i
                  << "] = " << (K * u_lam - kx0).lpNorm<Eigen::Infinity>()
                  << "\n";

        std::cout << "feas_constr[" << i << "] = " << nc << "\n";

        std::cout << "infeas_constr[" << i << "] = " << _constraint_to_go->dim()
                  << "\n";
    }

    TOC(solve_kkt_inner);

    // check
    if (!u_lam.allFinite() || u_lam.hasNaN())
    {
        throw HessianIndefinite("");
    }

    // save solution
    auto &res = _bp_res[i];
    auto &Lu = res.Lu;
    auto &lu = res.lu;
    auto &lam = res.glam;
    auto Lmu = u_lam.bottomLeftCorner(nc, _nx);
    auto lmu = u_lam.col(_nx).tail(nc);
    Lu = u_lam.topLeftCorner(_nu, _nx);
    lu = u_lam.col(_nx).head(_nu);
    lam = u_lam.col(_nx).tail(nc);
    res.Gx = Lmu;

    // save optimal value function
    TIC(upd_value_fn_inner);
    auto &value = _value[i];
    auto &S = value.S;
    auto &s = value.s;

    S.noalias() =
        tmp.Hxx + tmp.Hux.transpose() * Lu + constr_feas.C.transpose() * Lmu;
    S = (0.5 * (S + S.transpose())).eval();
    s.noalias() =
        tmp.hx + tmp.Hux.transpose() * lu + constr_feas.C.transpose() * lmu;

    THROW_NAN(S);
    THROW_NAN(s);
    TOC(upd_value_fn_inner);

    // With a fixed initial state the input of node 0 needs no feedback: its
    // step is a QP with the hard input bounds and the inequalities of nodes 0
    // and 1. The value function above stays the KKT one (it only sizes the
    // initial-state multiplier); on failure the KKT step is kept.
    if (i == 0 && _qp_solver && fixed_initial_state() &&
        has_first_input_inequalities())
    {
        solve_first_input_qp(constr_feas);
    }

    if (tmp.hinf.size() > 0)
    {
        // propagate infeasible constraint
        //        std::cout << "Cinf = \n" << tmp.Cinf.format(3) << "\n";
        //        std::cout << "Dinf = \n" << tmp.Dinf.format(3) << "\n";
        //        std::cout << "hinf = \n" << tmp.hinf.format(3) << "\n\n";

        tmp.Cinf += tmp.Dinf * Lu;
        tmp.hinf += tmp.Dinf * lu;

        // propagate infeasible constraint
        //        std::cout << "Lu = \n" << Lu.format(3) << "\n";
        //        std::cout << "Cinf_upd = \n" << tmp.Cinf.format(3) << "\n";
        //        std::cout << "hinf_upd = \n" << tmp.hinf.format(3) << "\n\n";

        // check linear dependence
        for (int j = 0; j < tmp.hinf.size(); j++)
        {
            // i-th infeasible constraint is in the form 0x = 0
            double hnorm = std::fabs(tmp.hinf[j]);
            double Cnorm = tmp.Cinf.row(j).lpNorm<Eigen::Infinity>();
            if (hnorm < 1e-16 && Cnorm < 1e-16)
            {
                if (_verbose)
                {
                    std::cout
                        << "warn at k = " << i
                        << ": removing linearly dependent constraint with "
                        << "|Ci| = " << Cnorm << ", |hi| = " << hnorm << "\n";
                }
                continue;
            }

            const int row = res.propagated_map.rows();
            res.propagated_map.conservativeResize(row + 1, Eigen::NoChange);
            res.propagated_map.row(row) = res.infeasible_map.row(j);
            _constraint_to_go->add(tmp.Cinf.row(j), tmp.hinf.row(j));
        }
    }
}

void IterativeLQR::optimize_initial_state()
{
    Eigen::VectorXd &dx = _bp_res[0].dx;
    Eigen::VectorXd &lam = _bp_res[0].dx_lam;

    // typical case: initial state is fixed
    if (fixed_initial_state())
    {
        dx.resize(_nx);
        _space->difference(state(0), _x_lb.col(0), dx);
        lam = -(_value[0].s + _value[0].S * dx);
        _bound_multiplier_max =
            std::max(_bound_multiplier_max, lam.cwiseAbs().maxCoeff());
        return;
    }

    // cost
    auto &S = _value[0].S;
    auto &s = _value[0].s;

    // constraints and bounds
    auto C = _constraint_to_go->C();
    auto h = _constraint_to_go->h();

    if (_log)
    {
        std::cout << "n_constr_x[0] = " << C.rows() << "\n";

        auto Csvd = C.jacobiSvd();
        Csvd.setThreshold(_svd_threshold);
        Eigen::VectorXd svC = Csvd.singularValues();
        std::cout << "sv(C[" << 0 << "]) in [" << svC.minCoeff() << ", "
                  << svC.maxCoeff() << "], rank = " << Csvd.rank() << "\n";
    }

    // hard bounds and inequalities: QP
    const bool solved_qp = _qp_solver && solve_initial_state_qp(S, s, C, h, dx, lam);

    if (!solved_qp)
    {
        // construct kkt matrix
        TIC(construct_state_kkt);
        Eigen::MatrixXd &K = _tmp[0].x_kkt;
        K.resize(s.size() + h.size(), s.size() + h.size());
        K.topLeftCorner(S.rows(), S.cols()) = S;
        K.topRightCorner(C.cols(), C.rows()) = C.transpose();
        K.bottomLeftCorner(C.rows(), C.cols()) = C;
        K.bottomRightCorner(C.rows(), C.rows()).setZero();
        TOC(construct_state_kkt);

        // residual vector
        Eigen::VectorXd k = _tmp[0].x_k0;
        k.resize(s.size() + h.size());
        k << -s, -h;

        THROW_NAN(K);
        THROW_NAN(k);

        // solve kkt equation
        TIC(solve_state_kkt);
        auto &lu = _tmp[0].x_lu;
        auto &qr = _tmp[0].x_qr;
        auto &ldlt = _tmp[0].x_ldlt;
        Eigen::VectorXd &dx_lam = _tmp[0].dx_lam;

        switch (_kkt_decomp_type)
        {
        case Lu:

            lu.compute(K);
            dx_lam = lu.solve(k);
            break;

        case Qr:

            qr.compute(K);
            dx_lam = qr.solve(k);
            break;

        case Ldlt:

            ldlt.compute(K);
            dx_lam = ldlt.solve(k);
            break;

        default:
            throw std::invalid_argument(
                "kkt decomposition supports only qr, lu, or ldlt");
        }
        TOC(solve_state_kkt);
        THROW_NAN(dx_lam);

        if (_log)
        {
            Eigen::VectorXd eigS = S.eigenvalues().real();
            std::cout << "eig(S[" << 0 << "]) in [" << eigS.minCoeff() << ", "
                      << eigS.maxCoeff() << "] \n";

            std::cout << "state_kkt_err = "
                      << (K * dx_lam - k).lpNorm<Eigen::Infinity>() << "\n";
        }

        // save solution
        dx = dx_lam.head(s.size());
        lam = dx_lam.tail(h.size());

    }

    // check constraints
    Eigen::MatrixXd Cinf = C;
    Eigen::VectorXd hinf = h;

    _constraint_to_go->clear();

    for (int i = 0; i < hinf.size(); i++)
    {
        // feasible, do nothing
        if (std::fabs(Cinf.row(i) * dx + hinf[i]) <
            _constraint_violation_threshold)
        {
            continue;
        }

        // infeasible, add it back to constraint to go
        // this will generate an infeasibility warning
        _constraint_to_go->add(Cinf.row(i), hinf.row(i));
    }
}

bool IterativeLQR::has_first_input_inequalities() const
{
    if (_inequality[0]->is_valid() || _inequality[1]->is_valid())
    {
        return true;
    }
    for (int j = 0; j < _nu; ++j)
    {
        if (_u_lb(j, 0) < _u_ub(j, 0) &&
            (std::isfinite(_u_lb(j, 0)) || std::isfinite(_u_ub(j, 0))))
        {
            return true;
        }
    }
    return false;
}

void IterativeLQR::inequality_rows(const Eigen::MatrixXd &Mx,
                                   const Eigen::VectorXd &mx,
                                   const Eigen::MatrixXd &Mu,
                                   const Eigen::VectorXd &mu,
                                   const Eigen::MatrixXd &M1,
                                   const Eigen::VectorXd &m1,
                                   Eigen::MatrixXd &A, Eigen::VectorXd &lo,
                                   Eigen::VectorXd &up)
{
    const int nz = Mu.cols();
    const auto u0 = input(0);
    std::vector<int> bounded;
    for (int j = 0; j < _nu; ++j)
    {
        if (_u_lb(j, 0) < _u_ub(j, 0) &&
            (std::isfinite(_u_lb(j, 0)) || std::isfinite(_u_ub(j, 0))))
        {
            bounded.push_back(j);
        }
    }
    auto &ineq0 = *_inequality[0];
    auto &ineq1 = *_inequality[1];
    const int n0 = ineq0.is_valid() ? ineq0.size() : 0;
    const int n1 = ineq1.is_valid() ? ineq1.size() : 0;
    const int nb = bounded.size();
    A.resize(nb + n0 + n1, nz);
    lo.resize(A.rows());
    up.resize(A.rows());

    // input bounds: lb <= u0 + du0 <= ub
    for (int r = 0; r < nb; ++r)
    {
        const int j = bounded[r];
        A.row(r) = Mu.row(j);
        lo[r] = _u_lb(j, 0) - u0(j) - mu(j);
        up[r] = _u_ub(j, 0) - u0(j) - mu(j);
    }
    // node 0: lb <= h0 + C0 dx0 + D0 du0 <= ub
    if (n0 > 0)
    {
        ineq0.linearize(state(0), u0, 0);
        A.middleRows(nb, n0).noalias() = ineq0.C() * Mx;
        A.middleRows(nb, n0).noalias() += ineq0.D() * Mu;
        const Eigen::VectorXd offset = ineq0.h() + ineq0.C() * mx + ineq0.D() * mu;
        lo.segment(nb, n0) = _ineq_lb[0] - offset;
        up.segment(nb, n0) = _ineq_ub[0] - offset;
    }
    // node 1: lb <= h1 + C1 dx1 <= ub (its input is not a QP variable: node
    // 1's own policy reacts to dx1, so input terms of node 1 are left out)
    if (n1 > 0)
    {
        ineq1.linearize(state(1), input(std::min(1, _N - 1)), 1);
        A.bottomRows(n1).noalias() = ineq1.C() * M1;
        const Eigen::VectorXd offset = ineq1.h() + ineq1.C() * m1;
        lo.tail(n1) = _ineq_lb[1] - offset;
        up.tail(n1) = _ineq_ub[1] - offset;
    }
}

bool IterativeLQR::run_qp(const ilqr::QpProblem &qp, int neq,
                          ilqr::QpResult &res)
{
    const auto started = std::chrono::steady_clock::now();
    try
    {
        res = _qp_solver->solve(qp);
    }
    catch (const std::exception &e)
    {
        res.solved = false;
        res.status = e.what();
    }
    _qp_info.seconds += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - started)
                            .count();
    ++_qp_info.calls;
    _qp_info.iterations += res.iterations;
    _qp_info.last_status = res.status;
    _qp_info.rows = qp.A.rows();
    if (!res.solved || !res.x.allFinite() || !res.y.allFinite())
    {
        ++_qp_info.failures;
        if (_verbose)
        {
            std::cout << "QP (" << _qp_info.backend << ") failed: " << res.status
                      << "; falling back to the equality-constrained step\n";
        }
        _qp_solver->reset();
        return false;
    }
    // Bound and inequality multipliers size the merit's constraint weight
    // (mu_c), which also weighs the inequality violation.
    int active = 0;
    for (int i = neq; i < qp.A.rows(); ++i)
    {
        active += std::abs(res.y[i]) > 1e-8;
        _bound_multiplier_max =
            std::max(_bound_multiplier_max, std::abs(res.y[i]));
    }
    _qp_info.active_rows = active;
    return true;
}

bool IterativeLQR::solve_initial_state_qp(const Eigen::MatrixXd &S,
                                          const Eigen::VectorXd &s,
                                          const Eigen::MatrixXd &C,
                                          const Eigen::VectorXd &h,
                                          Eigen::VectorXd &dx,
                                          Eigen::VectorXd &lam)
{
    TIC(solve_state_qp);
    const auto x0 = state(0);
    const int nx = _nx, neq = C.rows();

    // Rows: equalities from the constraints to go, then the finite state
    // bounds (retracted: lb <= x (+) dx <= ub linearized in the tangent
    // space), then the inequalities: du0 = Lu dx + lu and dx1 = A dx + B du0
    // + d follow from the policy of node 0.
    std::vector<int> bounded;
    for (int j = 0; j < _ns; ++j)
    {
        if (_x_lb(j, 0) < _x_ub(j, 0) &&
            (std::isfinite(_x_lb(j, 0)) || std::isfinite(_x_ub(j, 0))))
        {
            bounded.push_back(j);
        }
    }
    const int nb = bounded.size();
    const auto &res0 = _bp_res[0];
    const auto &dyn = _dyn[0];
    Eigen::MatrixXd Aineq;
    Eigen::VectorXd lineq, uineq;
    inequality_rows(Eigen::MatrixXd::Identity(nx, nx), Eigen::VectorXd::Zero(nx),
                    res0.Lu, res0.lu, dyn.A() + dyn.B() * res0.Lu,
                    dyn.B() * res0.lu + dyn.d, Aineq, lineq, uineq);
    const int nineq = Aineq.rows();

    ilqr::QpProblem qp;
    qp.H = S;
    qp.H = 0.5 * (qp.H + qp.H.transpose().eval());
    qp.H.diagonal().array() += _qp_regularization;
    qp.g = s;
    qp.A.resize(neq + nb + nineq, nx);
    qp.l.resize(neq + nb + nineq);
    qp.u.resize(neq + nb + nineq);
    qp.A.topRows(neq) = C;
    qp.l.head(neq) = -h;
    qp.u.head(neq) = -h;
    if (nb > 0)
    {
        const ilqr::StageGeometry geometry(
            *_space, x0, _evaluation_contexts[0]->geometry.get());
        const Eigen::MatrixXd R = geometry.retraction();
        for (int r = 0; r < nb; ++r)
        {
            const int j = bounded[r];
            qp.A.row(neq + r) = R.row(j);
            qp.l[neq + r] = _x_lb(j, 0) - x0(j);
            qp.u[neq + r] = _x_ub(j, 0) - x0(j);
        }
    }
    qp.A.bottomRows(nineq) = Aineq;
    qp.l.tail(nineq) = lineq;
    qp.u.tail(nineq) = uineq;

    ilqr::QpResult res;
    if (!run_qp(qp, neq, res))
    {
        return false;
    }
    dx = res.x;
    lam = res.y.head(neq);
    return true;
}

bool IterativeLQR::solve_first_input_qp(const FeasibleConstraint &constr)
{
    TIC(solve_input_qp);
    auto &tmp = _tmp[0];
    auto &res0 = _bp_res[0];
    const auto &dyn = _dyn[0];
    const int nc = constr.h.size();

    // the (fixed) initial-state step, as optimize_initial_state computes it
    Eigen::VectorXd dx0(_nx);
    _space->difference(state(0), _x_lb.col(0), dx0);

    Eigen::MatrixXd Aineq;
    Eigen::VectorXd lineq, uineq;
    inequality_rows(Eigen::MatrixXd::Zero(_nx, _nu), dx0,
                    Eigen::MatrixXd::Identity(_nu, _nu),
                    Eigen::VectorXd::Zero(_nu), dyn.B(),
                    dyn.A() * dx0 + dyn.d, Aineq, lineq, uineq);
    const int nineq = Aineq.rows();

    ilqr::QpProblem qp;
    qp.H = 0.5 * (tmp.Huu + tmp.Huu.transpose());
    qp.H.diagonal().array() += _qp_regularization;
    qp.g = tmp.hu + tmp.Hux * dx0;
    qp.A.resize(nc + nineq, _nu);
    qp.l.resize(nc + nineq);
    qp.u.resize(nc + nineq);
    qp.A.topRows(nc) = constr.D;
    qp.l.head(nc) = -(constr.h + constr.C * dx0);
    qp.u.head(nc) = qp.l.head(nc);
    qp.A.bottomRows(nineq) = Aineq;
    qp.l.tail(nineq) = lineq;
    qp.u.tail(nineq) = uineq;

    ilqr::QpResult res;
    if (!run_qp(qp, nc, res))
    {
        return false;
    }
    // du0 = Lu dx0 + lu and the equality multipliers glam + Gx dx0 are the
    // QP's (the KKT system has the QP's sign convention).
    res0.lu = res.x - res0.Lu * dx0;
    res0.glam = res.y.head(nc) - res0.Gx * dx0;
    return true;
}

void IterativeLQR::add_bound_constraint(int k)
{
    Eigen::RowVectorXd x_ei, u_ei;

    // state bounds
    u_ei.setZero(_nu);
    Eigen::MatrixXd state_C;
    Eigen::VectorXd state_h;
    stateEquality(k, state_C, state_h);
    for (int i = 0; i < state_h.size(); i++)
    {
        // if initial state is fixed, don't add
        // constraints for it
        if (k == 0 && fixed_initial_state())
        {
            continue;
        }

        x_ei = state_C.row(i);
        Eigen::Matrix<double, 1, 1> hd;
        hd(0) = state_h(i);
        _constraint_to_go->add(x_ei, u_ei, hd);
        if (_log)
        {
            std::cout << k << ": detected state equality constraint (index "
                      << i << ") \n";
        }
    }

    // input bounds
    x_ei.setZero(_nx);
    for (int i = 0; i < _nu; i++)
    {
        if (k == _N)
        {
            break;
        }

        // equality
        if (_u_lb(i, k) == _u_ub(i, k))
        {
            u_ei = u_ei.Unit(_nu, i);

            Eigen::Matrix<double, 1, 1> hd;
            hd(0) = _utrj(i, k) - _u_lb(i, k);

            _constraint_to_go->add(x_ei, u_ei, hd);

            if (_log)
            {
                std::cout << k << ": detected input equality constraint (index "
                          << i << ", value = " << _u_lb(i, k) << ") \n";
            }
        }
    }
}

void IterativeLQR::auglag_reset_tolerances()
{
    // eta_0 = rho^-0.1, omega_0 = 1 / rho, floored at the final tolerances.
    _auglag_eta = std::max(_constraint_violation_threshold,
                           std::pow(_rho, -0.1));
    _auglag_omega = std::max(_auglag_inner_tolerance, 1 / _rho);
}

bool IterativeLQR::auglag_inner_converged() const
{
    const double constraint_tol = _auglag_adaptive
        ? std::max(_constraint_violation_threshold, _auglag_eta)
        : _constraint_violation_threshold;
    const double defect_tol = _auglag_adaptive
        ? std::max(_defect_norm_threshold, _auglag_eta)
        : _defect_norm_threshold;
    const double stationarity_tol =
        _auglag_adaptive ? _auglag_omega : _auglag_inner_tolerance;
    return _fp_res->constraint_violation <= constraint_tol &&
        _fp_res->defect_norm <= defect_tol &&
        (std::abs(_fp_res->merit_der) <=
             stationarity_tol * (1 + std::abs(_fp_res->merit)) ||
         _fp_res->step_length <= _step_length_threshold * (1 + _utrj.norm()));
}

bool IterativeLQR::auglag_dual_converged() const
{
    for (int k = 0; k <= _N; ++k)
    {
        if (_auglag_cost[k]->multiplierResidual(
                _xtrj.col(k), _utrj.col(std::min(k, _N - 1)), k) >
            _constraint_violation_threshold)
        {
            return false;
        }
    }
    return true;
}

void IterativeLQR::auglag_update_multipliers()
{
    for (int k = 0; k <= _N; ++k)
    {
        _auglag_cost[k]->update_lam(_xtrj.col(k),
                                    _utrj.col(std::min(k, _N - 1)), k);
        _lam_bound_x.col(k) =
            _auglag_cost[k]->getStateMultiplier() * _cost[k].scale;
        if (k < _N)
        {
            _lam_bound_u.col(k) =
                _auglag_cost[k]->getInputMultiplier() * _cost[k].scale;
        }
    }
}

bool IterativeLQR::auglag_update()
{
    if (!_enable_auglag || !auglag_inner_converged())
    {
        return false;
    }
    if (_fp_res->bound_violation <= _constraint_violation_threshold &&
        auglag_dual_converged())
    {
        return false;
    }

    if (_verbose)
    {
        std::cout << "[ilqr] performing auglag update\n";
    }

    // LANCELOT outer step: bounds within eta update the duals and tighten
    // both tolerances; otherwise raise the penalty, keep the duals and
    // restart the tolerances from the new penalty.
    const bool auglag_success =
        !_auglag_adaptive || _fp_res->bound_violation <= _auglag_eta;
    if (_auglag_adaptive && !auglag_success)
    {
        _rho = std::min(_rho_max, _rho * _rho_growth_factor);
        auglag_reset_tolerances();
    }

    // Update duals with the penalty used to solve this subproblem. Increase
    // the next penalty only when primal feasibility is not improving enough.
    if (auglag_success)
    {
        auglag_update_multipliers();
    }
    if (_auglag_adaptive)
    {
        if (auglag_success)
        {
            // The schedule assumes a penalty > 1; with rho <= 1 it would
            // not tighten, so a violation sitting at eta would count as a
            // success forever and the penalty would never grow.
            const double rho_eff = std::max(_rho, _rho_growth_factor);
            _auglag_eta = std::max(_constraint_violation_threshold,
                                   _auglag_eta * std::pow(rho_eff, -0.9));
            _auglag_omega =
                std::max(_auglag_inner_tolerance, _auglag_omega / rho_eff);
        }
    }
    else if (_fp_res->bound_violation > _constraint_violation_threshold &&
             _fp_res->bound_violation >
                 _auglag_progress_ratio * _auglag_previous_violation)
    {
        _rho = std::min(_rho_max, _rho * _rho_growth_factor);
    }
    _auglag_previous_violation = _fp_res->bound_violation;
    for (auto &cost : _auglag_cost)
    {
        cost->setRho(_rho);
    }

    _fp_res->rho = _rho;
    _fp_res->mu_b = _lam_bound_u.lpNorm<1>() + _lam_bound_x.lpNorm<1>();
    _fp_res->cost = compute_cost(_xtrj, _utrj);
    _fp_res->merit = compute_merit_value(_fp_res->mu_f, _fp_res->mu_c,
                                         _fp_res->cost, _fp_res->defect_norm,
                                         _fp_res->constraint_violation);
    // The objective has changed, so old filter entries are no longer
    // comparable.
    _it_filt.clear();
    return true;
}

bool IterativeLQR::increase_regularization()
{
    // Starting from zero used to jump directly to 1000 with the default
    // growth factor, overwhelming small running costs on long horizons.
    const double next =
        std::max({_hxx_reg_base, 1e-9, _hxx_reg * _hxx_reg_growth_factor});
    if (!std::isfinite(next) || next > 1e12)
    {
        if (_rti)
        {
            // A controller must not stop on a bad tick. The regularization
            // persists across real-time iterations, so rejected steps under a
            // fast-changing problem accumulate: restart it instead.
            _hxx_reg = std::max(_hxx_reg_base, _hxx_reg_initial);
            if (_verbose)
            {
                std::cout << "[ilqr] regularization limit reached, restarting\n";
            }
            return false;
        }
        // Offline, stop the solve and keep the last accepted trajectory
        // (solve returns false) rather than discarding the run.
        throw ilqr::RegularizationLimit("iLQR regularization limit exceeded");
    }
    _hxx_reg = next;
    return true;
}

void IterativeLQR::reduce_regularization()
{
    _hxx_reg /= std::pow(_hxx_reg_growth_factor, 1. / 3.);

    if (_hxx_reg < _hxx_reg_base)
    {
        _hxx_reg = _hxx_reg_base;
    }
}

IterativeLQR::FeasibleConstraint IterativeLQR::handle_constraints(int i)
{
    TIC(handle_constraints_inner);

    // some shorthands for..

    // ..dynamics
    auto &dyn = _dyn[i];
    const auto &A = dyn.A();
    const auto &B = dyn.B();
    const auto &d = dyn.d; // note: has been computed during linearization phase

    // ..workspace
    auto &tmp = _tmp[i];
    auto &Cf = tmp.Cf;
    auto &Df = tmp.Df;
    auto &hf = tmp.hf;
    auto &cod = tmp.ccod;
    auto &qr = tmp.cqr;
    auto &svd = tmp.csvd;

    // ..backward pass result
    auto &res = _bp_res[i];

    TIC(constraint_prepare_inner);
    // back-propagate constraint to go from next step to current step
    res.next_constraint_C = _constraint_to_go->C();
    _constraint_to_go->propagate_backwards(
        A, B, d, tmp.sparse_A ? &tmp.A_sparse : nullptr,
        tmp.sparse_B ? &tmp.B_sparse : nullptr);

    // add current step intermediate constraint
    _constraint_to_go->add(_constraint[i]);

    // add bounds
    add_bound_constraint(i);

    // number of constraints
    int nc = _constraint_to_go->dim();
    res.feasible_map.setZero(0, nc);
    res.propagated_map.setZero(0, nc);
    res.infeasible_map.setZero(0, nc);

    if (_log)
    {
        std::cout << "n_constr[" << i << "] = " << nc << "\n";
    }

    // no constraint to handle, do nothing
    if (nc == 0)
    {
        Cf.setZero(0, _nx);
        Df.setZero(0, _nu);
        hf.setZero(0);
        tmp.hinf.setZero(0);
        return FeasibleConstraint{Cf, Df, hf};
    }

    // decompose constraint into a feasible and infeasible components
    auto &Ctmp = tmp.Ctg, &Dtmp = tmp.Dtg;
    auto &htmp = tmp.htg;
    _constraint_to_go->copyTo(Ctmp, Dtmp, htmp);
    TOC(constraint_prepare_inner);
    THROW_NAN(Ctmp);
    THROW_NAN(Dtmp);
    THROW_NAN(htmp);

    //    std::cout << "C = \n" << Ctmp.format(3) << "\n";
    //    std::cout << "D = \n" << Dtmp.format(3) << "\n";
    //    std::cout << "h = \n" << htmp.format(3) << "\n";

    // it is rather common for D to contain exact zero rows,
    // we can directly consider them as unsatisfied constr
    _constraint_to_go->clear();
    const int nc_total = nc;

    // Keep the original row indices so duals can be returned in the
    // original basis.
    auto &kept = tmp.kept_rows;
    kept.clear();
    for (int j = 0; j < nc_total; j++)
    {
        if (Dtmp.row(j).lpNorm<Eigen::Infinity>() != 0)
        {
            kept.push_back(j);
        }
    }
    res.propagated_map.setZero(nc_total - int(kept.size()), nc_total);
    auto &C = tmp.Cp, &D = tmp.Dp;
    auto &h = tmp.hp;
    C.resize(kept.size(), Ctmp.cols());
    D.resize(kept.size(), Dtmp.cols());
    h.resize(kept.size());
    for (int j = 0, pruned_idx = 0, row = 0; j < nc_total; j++)
    {
        if (pruned_idx < int(kept.size()) && kept[pruned_idx] == j)
        {
            D.row(pruned_idx) = Dtmp.row(j);
            C.row(pruned_idx) = Ctmp.row(j);
            h(pruned_idx) = htmp(j);
            pruned_idx++;
        }
        else
        {
            res.propagated_map(row++, j) = 1;
            _constraint_to_go->add(Ctmp.row(j), htmp.row(j));
        }
    }

    nc = kept.size();
    res.nc = nc;

    if (_log)
    {
        std::cout << "n_constr[" << i << "] = " << nc << " after pruning \n";
    }

    // no constraint to handle, do nothing
    if (nc == 0)
    {
        Cf.setZero(0, _nx);
        Df.setZero(0, _nu);
        hf.setZero(0);
        tmp.hinf.setZero(0);
        return FeasibleConstraint{Cf, Df, hf};
    }

    // cod of D
    TIC(constraint_decomp_inner);
    int rank = -1;
    switch (_constr_decomp_type)
    {
    case Cod:
        cod.setThreshold(_svd_threshold);
        cod.compute(D);
        rank = cod.rank();
        if (cod.maxPivot() < _svd_threshold)
        {
            rank = 0;
        }
        tmp.codQ = cod.matrixQ();
        break;

    case Qr:
        qr.setThreshold(_svd_threshold);
        qr.compute(D);
        rank = qr.rank();
        if (qr.maxPivot() < _svd_threshold)
        {
            rank = 0;
        }
        tmp.codQ = qr.matrixQ();
        tmp.codP = qr.colsPermutation();
        if (_log)
        {
            std::cout << "matrixR diagonal entries = "
                      << qr.matrixR().diagonal().head(rank).transpose().format(
                             2)
                      << "\n";
        }
        break;

    case Svd:
        svd.setThreshold(_svd_threshold);
        svd.compute(D, Eigen::ComputeFullU);
        rank = svd.rank();
        if (svd.singularValues()[0] < _svd_threshold)
        {
            rank = 0;
        }
        tmp.codQ = svd.matrixU();
        break;

    default:
        throw std::invalid_argument(
            "constraint decomposition supports only qr, svd, or cod");
    }

    THROW_NAN(tmp.codQ);
    MatConstRef codQ1 = tmp.codQ.leftCols(rank);
    MatConstRef codQ2 = tmp.codQ.rightCols(nc - rank);
    TOC(constraint_decomp_inner);

    // codQ^T times the row selector: scatter its columns
    res.feasible_map.setZero(rank, nc_total);
    res.infeasible_map.setZero(nc - rank, nc_total);
    for (int j = 0; j < nc; ++j)
    {
        res.feasible_map.col(kept[j]) = codQ1.row(j).transpose();
        res.infeasible_map.col(kept[j]) = codQ2.row(j).transpose();
    }

    // feasible part
    TIC(constraint_upd_to_go_inner);
    Cf.noalias() = codQ1.transpose() * C;
    Df.noalias() = codQ1.transpose() * D;
    hf.noalias() = codQ1.transpose() * h;

    // infeasible part
    tmp.Dinf.noalias() = codQ2.transpose() * D;
    tmp.Cinf.noalias() = codQ2.transpose() * C;
    tmp.hinf.noalias() = codQ2.transpose() * h;

    //    std::cout << "Cfeas = \n" << Cf.format(3) << "\n";
    //    std::cout << "Dfeas = \n" << Df.format(3) << "\n";
    //    std::cout << "hfeas = \n" << hf.format(3) << "\n";

    //    // regularize feasible part
    //    for(int j = 0; j < rank; j++)
    //    {
    //        double rjj = qr.matrixR()(j, j);
    //        double r_mult = _svd_threshold*(1 + qr.maxPivot())/std::fabs(rjj);

    //        if(r_mult <= 1.0)
    //        {
    //            continue;
    //        }

    //        tmp.Dinf.conservativeResize(tmp.Dinf.rows()+1, tmp.Dinf.cols());
    //        tmp.Dinf.bottomRows<1>() = Df.row(j);

    //        tmp.Cinf.conservativeResize(tmp.Cinf.rows()+1, tmp.Cinf.cols());
    //        tmp.Cinf.bottomRows<1>() = Cf.row(j);

    //        tmp.hinf.conservativeResize(tmp.hinf.size() + 1);
    //        tmp.hinf(tmp.hinf.size() - 1) = hf(j);

    //        Df.row(j) *= std::sqrt(r_mult);

    //    }

    //    std::cout << "Dfeas_upd = \n" << Df.format(3) << "\n";

    return FeasibleConstraint{Cf, Df, hf};
}
