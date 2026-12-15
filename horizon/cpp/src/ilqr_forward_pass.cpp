#include "ilqr/ilqr_impl.h"
#include <cstdio>
#include <map>

bool IterativeLQR::forward_pass(double alpha)
{
    TIC(forward_pass);

    // reset values
    _fp_res->accepted = false;
    _fp_res->alpha = alpha;
    _fp_res->hxx_reg = _hxx_reg;

    // compute step
    for (int k = 0; k <= _N; ++k)
    {
        _space->integrate(_xtrj.col(k), alpha * _dx.col(k),
                          _fp_res->xtrj.col(k));
    }
    _fp_res->utrj.noalias() = _utrj + _du * alpha;

    // set cost value and constraint violation after the forward pass
    _fp_res->cost = compute_cost(_fp_res->xtrj, _fp_res->utrj);
    _fp_res->constraint_violation =
        compute_constr(_fp_res->xtrj, _fp_res->utrj);
    _fp_res->defect_norm = compute_defect(_fp_res->xtrj, _fp_res->utrj);
    _fp_res->bound_violation =
        compute_bound_penalty(_fp_res->xtrj, _fp_res->utrj);

    return true;
}

double IterativeLQR::compute_merit_slope(double cost_slope, double mu_f,
                                         double mu_c, double defect_norm,
                                         double constr_viol)
{
    // see Nocedal and Wright, Theorem 18.2, pg. 541
    // available online
    // http://www.apmath.spbu.ru/cnsa/pdf/monograf/Numerical_Optimization2006.pdf

    // An elastic QP step removes only part of the inequality violation.
    if (hpipm_step())
    {
        constr_viol = std::max(0.0, constr_viol - _elastic_residual);
    }

    if (_merit_node_weights.size() == _N + 1)
    {
        // J p = -h, so the L1 term decreases at the rate of its value.
        return cost_slope - mu_f * defect_norm -
            node_constraint_penalty(_fp_res->constraint_values, mu_c,
                                    constr_viol);
    }
    return cost_slope - mu_f * defect_norm - mu_c * constr_viol;
}

double IterativeLQR::node_constraint_penalty(const Eigen::VectorXd &node_l1,
                                             double mu_c,
                                             double constr_viol) const
{
    // node_l1 holds |h_i|_1 from the compute_constr call that produced
    // constr_viol. Stage norms enter constr_viol averaged over the horizon,
    // the terminal norm unscaled; the multipliers belong to the unscaled
    // h_i, so each node is weighed by its own multiplier norm. Equality
    // bounds and other terms keep the global weight.
    double nodes = 0, penalty = 0;
    for (int i = 0; i <= _N; ++i)
    {
        nodes += node_l1[i] / (i < _N ? _N : 1);
        penalty += _merit_node_weights[i] * node_l1[i];
    }
    return penalty + mu_c * std::max(0.0, constr_viol - nodes);
}

double IterativeLQR::compute_cost_slope()
{
    TIC(compute_cost_slope);

    double der = 0.;

    for (int i = 0; i < _N; i++)
    {
        auto du = _du.col(i);
        auto dx = _dx.col(i);
        der += _cost[i].r().dot(du) + _cost[i].q().dot(dx);
    }

    auto dx = _dx.col(_N);
    der += _cost[_N].q().dot(dx);

    // soft inequality rows: the change of their (convex) penalty in the
    // QP model bounds its directional derivative from above
    if (hpipm_step())
    {
        der += _soft_penalty_change;
    }

    return der;
}

double IterativeLQR::compute_cost_curvature() const
{
    double curvature = 0.;
    for (int i = 0; i < _N; i++)
    {
        const auto du = _du.col(i);
        const auto dx = _dx.col(i);
        curvature += dx.dot(_cost[i].Q() * dx) + du.dot(_cost[i].R() * du) +
            2 * du.dot(_cost[i].P() * dx);
    }
    const auto dx = _dx.col(_N);
    curvature += dx.dot(_cost[_N].Q() * dx);
    return curvature;
}

double IterativeLQR::compute_merit_value(double mu_f, double mu_c, double cost,
                                         double defect_norm, double constr_viol)
{
    // we define a merit function as follows
    // m(alpha) = J + mu_f * |D| + mu_c * |G|
    // where:
    //   i) J is the cost
    //  ii) D is the vector of defects (or gaps)
    // iii) G is the vector of equality constraints
    //  iv) mu_f (feasibility) is an estimate of the largest lag. mult.
    //      for the dynamics constraint (a.k.a. co-state)
    //   v) mu_c (constraint) is an estimate of the largest lag. mult.
    //      for the equality constraints

    if (_merit_node_weights.size() == _N + 1)
    {
        return cost + mu_f * defect_norm +
            node_constraint_penalty(_fp_res->constraint_values, mu_c,
                                    constr_viol);
    }
    return cost + mu_f * defect_norm + mu_c * constr_viol;
}

std::pair<double, double>
IterativeLQR::compute_merit_weights(double cost_der, double defect_norm,
                                    double constr_viol)
{
    TIC(compute_merit_weights);

    // note: we here assume dx = 0, since this function runs before
    // the forward pass

    double lam_x_max = 0.0;
    double lam_g_max = _bound_multiplier_max;

    for (int i = 0; i < _N; i++)
    {
        // compute largest multiplier..
        lam_x_max = std::max(lam_x_max, _lam_x.col(i).cwiseAbs().maxCoeff());

        // ..for constraints (lam_g = TBD)
        if (_lam_g[i].size() > 0)
        {
            lam_g_max = std::max(lam_g_max, _lam_g[i].cwiseAbs().maxCoeff());
        }
    }
    if (_lam_g[_N].size())
    {
        lam_g_max = std::max(lam_g_max, _lam_g[_N].cwiseAbs().maxCoeff());
    }

    const double merit_safety_factor = 2.0;
    // Feasibility measures average intermediate residuals over the horizon;
    // KKT multipliers correspond to the unscaled equality equations.
    double mu_f = _N * lam_x_max * merit_safety_factor;
    double mu_c = std::max(_N * lam_g_max * merit_safety_factor, 0.0);

    // An exact L1 penalty needs weights above the dual norm of each node's
    // multipliers, |lam_i|_inf. The horizon-wide maximum (times N on the
    // terminal node, whose violation is not averaged) satisfies that, but
    // is much larger than needed on most nodes and rejects good steps when
    // curved constraints make the trial point infeasible to second order.
    _merit_node_weights.resize(0);
    if (_node_merit_weights)
    {
        double node_max = 0;
        for (int i = 0; i <= _N; ++i)
        {
            if (_lam_g[i].size() > 0)
            {
                node_max = std::max(node_max, _lam_g[i].cwiseAbs().maxCoeff());
            }
        }
        _merit_node_weights.setZero(_N + 1);
        for (int i = 0; i <= _N; ++i)
        {
            const double own =
                _lam_g[i].size() > 0 ? _lam_g[i].cwiseAbs().maxCoeff() : 0.0;
            _merit_node_weights[i] =
                merit_safety_factor * std::max(own, 0.01 * node_max);
        }
    }

    //    double g = defect_norm + mu_c/mu_f*constr_viol;
    //    double rho = 0.5;
    //    double mu = 2.0 * cost_der / ((1 - rho)*g);
    //    mu = std::max(mu, 0.0);

    return {mu_f, mu_c};
}

double IterativeLQR::compute_cost(const Eigen::MatrixXd &xtrj,
                                  const Eigen::MatrixXd &utrj)
{
    TIC(compute_cost);
    ++_fp_res->value_evaluations;
    prepareEvaluationBatches(xtrj, utrj, false);

    double cost = 0.0;

    // reset constr value to nan
    for (auto &item : _cost_values)
    {
        item.second.setConstant(std::numeric_limits<double>::quiet_NaN());
    }

    // intermediate cost: nodes evaluate in parallel, the sum stays in
    // node order so the result does not depend on the thread count
    _node_cost.resize(_N);
    parallel_for_nodes(
        [&](int i)
        { _node_cost[i] = _cost[i].evaluate(xtrj.col(i), utrj.col(i), i); });
    for (int i = 0; i < _N; i++)
    {
        cost += _node_cost[i] / _N;

        // optionally (TBD) save values of single costs acting on this node
        for (auto it : _cost[i].items)
        {
            // not updating items uninitialized (item vs item_cost)
            auto value = _cost_values.find(it->getName());
            if (value != _cost_values.end())
            {
                value->second(i) = it->getCostEvaluated();
            }
        }
    }

    // add final cost
    // note: u not used
    // todo: enforce this!
    cost += _cost[_N].evaluate(xtrj.col(_N), utrj.col(_N - 1), _N);
    for (auto &item : _cost[_N].items)
    {
        auto it = _cost_values.find(item->getName());
        if (it != _cost_values.end())
        {
            it->second(_N) = item->getCostEvaluated();
        }
    }

    return cost + compute_soft_penalty(xtrj, utrj);
}

namespace
{
// v >= 0 below lb or above ub, zero inside
double row_violation(double g, double lb, double ub)
{
    return std::max({0.0, lb - g, g - ub});
}
} // namespace

double IterativeLQR::compute_soft_penalty(const Eigen::MatrixXd &xtrj,
                                          const Eigen::MatrixXd &utrj)
{
    bool any = false;
    for (int k = 0; k <= _N; ++k)
    {
        any = any || _soft_inequality[k]->is_valid();
    }
    for (const auto &reg : _batched_ineq)
    {
        any = any || reg.soft();
    }
    if (!any)
    {
        return 0;
    }
    prepare_batched_inequalities(xtrj, false);
    _node_soft_penalty.setZero(_N + 1);
    auto node = [&](int k)
    {
        auto &soft = *_soft_inequality[k];
        double penalty = 0;
        if (soft.is_valid())
        {
            soft.evaluate(xtrj.col(k), utrj.col(std::min(k, _N - 1)), k);
            const auto g = soft.h();
            for (int i = 0; i < g.size(); ++i)
            {
                const double v =
                    row_violation(g[i], _soft_lb[k][i], _soft_ub[k][i]);
                penalty += _soft_l1[k][i] * v + .5 * _soft_l2[k][i] * v * v;
            }
            for (auto &item : soft.items)
            {
                _constr_values.at(item->getName()).col(k) = item->h();
            }
        }
        for (const auto &reg : _batched_ineq)
        {
            const int bk = reg.node_to_batch[k];
            if (!reg.soft() || bk < 0)
            {
                continue;
            }
            const auto v = reg.batch->values(bk);
            for (int i = 0; i < v.size(); ++i)
            {
                const double viol = row_violation(v[i], reg.lb[i], reg.ub[i]);
                penalty += reg.soft_l1 * viol + .5 * reg.soft_l2 * viol * viol;
            }
        }
        _node_soft_penalty[k] = penalty * _cost[k].scale;
    };
    parallel_for_nodes(node, [&]() { node(_N); });
    // summed in node order: independent of the thread count
    double total = 0;
    for (int k = 0; k <= _N; ++k)
    {
        total += _node_soft_penalty[k];
    }
    return total;
}

double IterativeLQR::compute_bound_penalty(const Eigen::MatrixXd &xtrj,
                                           const Eigen::MatrixXd &utrj)
{
    TIC(compute_bound_penalty);

    // Maximum component violation, so the stopping tolerance applies to
    // every bound independently of the horizon length.
    double res = 0;
    for (int k = 0; k <= _N; ++k)
    {
        for (int j = 0; j < _ns; ++j)
        {
            if (_x_lb(j, k) < _x_ub(j, k))
            {
                res = std::max(
                    {res, _x_lb(j, k) - xtrj(j, k), xtrj(j, k) - _x_ub(j, k)});
            }
        }
    }
    for (int k = 0; k < _N; ++k)
    {
        for (int j = 0; j < _nu; ++j)
        {
            if (_u_lb(j, k) < _u_ub(j, k))
            {
                res = std::max(
                    {res, _u_lb(j, k) - utrj(j, k), utrj(j, k) - _u_ub(j, k)});
            }
        }
    }
    return res;
}

double IterativeLQR::compute_inequality_violation(const Eigen::MatrixXd &xtrj,
                                                  const Eigen::MatrixXd &utrj)
{
    _node_ineq_violation.setZero(_N + 1);
    prepare_batched_inequalities(xtrj, false);
    auto node = [&](int k)
    {
        double violation = 0;
        for (const auto &reg : _batched_ineq)
        {
            const int bk = reg.node_to_batch[k];
            if (reg.soft() || bk < 0)
            {
                continue;
            }
            const auto v = reg.batch->values(bk);
            for (int i = 0; i < v.size(); ++i)
            {
                violation += row_violation(v[i], reg.lb[i], reg.ub[i]);
            }
        }
        auto &ineq = *_inequality[k];
        if (ineq.is_valid())
        {
            // the final node's input is not used
            ineq.evaluate(xtrj.col(k), utrj.col(std::min(k, _N - 1)), k);
            const auto g = ineq.h();
            for (auto &item : ineq.items)
            {
                _constr_values.at(item->getName()).col(k) = item->h();
            }
            violation += (_ineq_lb[k] - g).cwiseMax(0.0).sum() +
                (g - _ineq_ub[k]).cwiseMax(0.0).sum();
        }
        // hard (inequality) bounds are rows of the structured QP
        if (hpipm_step())
        {
            for (int j = 0; j < _ns; ++j)
            {
                if (_x_lb(j, k) < _x_ub(j, k))
                {
                    violation +=
                        row_violation(xtrj(j, k), _x_lb(j, k), _x_ub(j, k));
                }
            }
            for (int j = 0; k < _N && j < _nu; ++j)
            {
                if (_u_lb(j, k) < _u_ub(j, k))
                {
                    violation +=
                        row_violation(utrj(j, k), _u_lb(j, k), _u_ub(j, k));
                }
            }
        }
        _node_ineq_violation[k] = violation;
    };
    if (hpipm_step())
    {
        parallel_for_nodes(node, [&]() { node(_N); });
    }
    else
    {
        // nodes 0 and 1 only
        node(0);
        node(1);
    }
    double violation = 0;
    for (int k = 0; k <= _N; ++k)
    {
        violation += _node_ineq_violation[k];
    }
    for (const auto &reg : _batched_ineq)
    {
        auto &record = _constr_values.at(reg.name);
        for (std::size_t i = 0; i < reg.indices.size(); ++i)
        {
            record.col(reg.indices[i]) = reg.batch->values(i);
        }
    }
    return violation;
}

double IterativeLQR::compute_constr(const Eigen::MatrixXd &xtrj,
                                    const Eigen::MatrixXd &utrj)
{
    TIC(compute_constr);

    double constr = 0.0;

    // reset constr value to nan
    for (auto &item : _constr_values)
    {
        item.second.setConstant(std::numeric_limits<double>::quiet_NaN());
    }

    // intermediate constraint violation
    for (int i = 0; i < _N; i++)
    {
        if (!_constraint[i].is_valid())
        {
            continue;
        }

        _constraint[i].evaluate(xtrj.col(i), utrj.col(i), i);
        _fp_res->constraint_values[i] = _constraint[i].h().lpNorm<1>();
        constr += _fp_res->constraint_values[i] / _N;

        // optionally (TBD) save values of single constraints acting on this
        // node
        for (auto it : _constraint[i].items)
        {
            _constr_values[it->getName()].col(i) = it->h();
        }
    }

    // inequalities of nodes 0 and 1 (hard rows of the QP)
    constr += compute_inequality_violation(xtrj, utrj) / _N;

    // state and input equality constraint violation
    for (int k = 0; k <= _N; ++k)
    {
        if (_x_lb.col(k).allFinite() && _x_lb.col(k).isApprox(_x_ub.col(k), 0))
        {
            Eigen::VectorXd gap(_nx);
            _space->difference(_x_lb.col(k), xtrj.col(k), gap);
            constr += gap.lpNorm<1>() / _N;
        }
        else
        {
            for (int j = 0; j < _ns; ++j)
            {
                if (_x_lb(j, k) == _x_ub(j, k))
                {
                    constr += std::abs(xtrj(j, k) - _x_lb(j, k)) / _N;
                }
            }
        }
    }

    auto ueq = _u_lb.array() == _u_ub.array();
    constr += ueq.select(_u_lb - utrj, 0).lpNorm<1>() / _N;

    // add final constraint violation
    if (_constraint[_N].is_valid())
    {
        // note: u not used
        // todo: enforce this!
        _constraint[_N].evaluate(xtrj.col(_N), utrj.col(_N - 1), _N);
        _fp_res->constraint_values[_N] = _constraint[_N].h().lpNorm<1>();
        constr += _fp_res->constraint_values[_N];
        for (auto &item : _constraint[_N].items)
        {
            _constr_values[item->getName()].col(_N) = item->h();
        }
    }

    return constr;
}

double IterativeLQR::compute_defect(const Eigen::MatrixXd &xtrj,
                                    const Eigen::MatrixXd &utrj)
{
    TIC(compute_defect);

    double defect = 0.0;

    // compute defects on given trajectory
    parallel_for_nodes(
        [&](int i)
        {
            _dyn[i].computeDefect(xtrj.col(i), utrj.col(i), xtrj.col(i + 1),
                                  i, _tmp[i].defect);
        });
    for (int i = 0; i < _N; i++)
    {
        defect += _tmp[i].defect.lpNorm<1>();

        _fp_res->defect_values.col(i) = _tmp[i].defect;
    }

    return defect / _N;
}

bool IterativeLQR::line_search(int iter)
{
    TIC(line_search);

    const double step_reduction_factor = 0.5;
    const double alpha_min = _alpha_min;
    double alpha = _step_length;
    const double eta = _line_search_accept_ratio;

    // fill newton step length
    _fp_res->step_length = std::sqrt(_dx.squaredNorm() + _du.squaredNorm());

    // compute merit function weights
    double cost_der = compute_cost_slope();
    auto [mu_f, mu_c] = compute_merit_weights(cost_der, _fp_res->defect_norm,
                                              _fp_res->constraint_violation);

    _fp_res->mu_f = mu_f;
    _fp_res->mu_c = mu_c;
    _fp_res->rho = _rho;

    // compute merit function initial value
    double merit =
        compute_merit_value(mu_f, mu_c, _fp_res->cost, _fp_res->defect_norm,
                            _fp_res->constraint_violation);

    // compute merit function directional derivative

    double merit_der =
        compute_merit_slope(cost_der, mu_f, mu_c, _fp_res->defect_norm,
                            _fp_res->constraint_violation);

    _fp_res->f_der = cost_der;
    _fp_res->merit_der = merit_der;
    // Debug: compare the analytic cost and merit slopes with forward
    // differences along the search direction (overwrites the trial buffers,
    // which every trial below recomputes).
    if (_slope_check)
    {
        const double cost0 = _fp_res->cost,
                     defect0 = _fp_res->defect_norm,
                     constr0 = _fp_res->constraint_violation,
                     bound0 = _fp_res->bound_violation;
        const Eigen::VectorXd values0 = _fp_res->constraint_values;
        std::cout << "[slope] iter " << iter << " cost_der " << cost_der
                  << " merit_der " << merit_der;
        for (double h : {1e-4, 1e-6})
        {
            forward_pass(h);
            const double m = compute_merit_value(
                mu_f, mu_c, _fp_res->cost, _fp_res->defect_norm,
                _fp_res->constraint_violation);
            std::cout << " | h=" << h << " cost_fd " << (_fp_res->cost - cost0) / h
                      << " merit_fd " << (m - merit) / h;
        }
        std::cout << "\n";
        // Profile: every K >= 2 iterations, each term's departure from its
        // linear prediction along the step, f(a) - f(0) - a f'(0), with
        // f'(0) by a forward difference at 1e-6. Costs and constraint L1
        // norms carry the solver's node weights (1/N running, 1 final).
        if (_slope_check >= 2 && iter % _slope_check == 0)
        {
            const std::vector<double> alphas = {0., 1e-6, 1. / 64, 1. / 16,
                                                1. / 4, 1.};
            std::vector<std::map<std::string, double>> rows;
            for (double a : alphas)
            {
                forward_pass(a);
                std::map<std::string, double> row;
                for (const auto &item : _cost_values)
                {
                    double v = 0;
                    for (int k = 0; k <= _N; ++k)
                    {
                        if (std::isfinite(item.second(k)))
                        {
                            v += item.second(k) / (k < _N ? _N : 1);
                        }
                    }
                    row["cost:" + item.first] = v;
                }
                double al = 0;
                for (int k = 0; k <= _N; ++k)
                {
                    al += _auglag_cost[k]->getCostEvaluated() /
                        (k < _N ? _N : 1);
                }
                row["cost:bounds"] = al;
                row["cost:TOTAL"] = _fp_res->cost;
                for (const auto &item : _constr_values)
                {
                    double v = 0;
                    for (int k = 0; k <= _N; ++k)
                    {
                        const double n = item.second.col(k).lpNorm<1>();
                        if (std::isfinite(n))
                        {
                            v += n / (k < _N ? _N : 1);
                        }
                    }
                    row["constr:" + item.first] = v;
                }
                row["constr:TOTAL"] = _fp_res->constraint_violation;
                row["defect:TOTAL"] = _fp_res->defect_norm;
                row["MERIT"] = compute_merit_value(
                    mu_f, mu_c, _fp_res->cost, _fp_res->defect_norm,
                    _fp_res->constraint_violation);
                rows.push_back(row);
            }
            std::cout << "[profile] iter " << iter << " merit_der " << merit_der
                      << " mu_c " << mu_c << " mu_f " << mu_f
                      << "  value(0), slope, then f(a)-f(0)-a*slope at a =";
            for (std::size_t j = 2; j < alphas.size(); ++j)
            {
                std::cout << " " << alphas[j];
            }
            std::cout << "\n";
            for (const auto &entry : rows[0])
            {
                const std::string &name = entry.first;
                const double f0 = entry.second,
                             slope = (rows[1][name] - f0) / alphas[1];
                std::printf("[profile]   %-28s %12.5g %12.5g |", name.c_str(),
                            f0, slope);
                for (std::size_t j = 2; j < alphas.size(); ++j)
                {
                    std::printf(" %11.4g",
                                rows[j][name] - f0 - alphas[j] * slope);
                }
                std::printf("\n");
            }
            std::fflush(stdout);
        }
        _fp_res->cost = cost0;
        _fp_res->defect_norm = defect0;
        _fp_res->constraint_violation = constr0;
        _fp_res->bound_violation = bound0;
        _fp_res->constraint_values = values0;
    }
    _fp_res->auglag_eta = _auglag_eta;
    _fp_res->auglag_omega = _auglag_omega;
    _fp_res->auglag_inner = _enable_auglag && auglag_inner_converged();

    if (iter == 0 && !_rti)
    {
        reset_iterate_filter();
        _fp_res->accepted = true;

        _fp_res->alpha = 0;
        _fp_res->accepted = iter == 0;
        _fp_res->merit = merit;
        report_result(*_fp_res);
    }

    // An AL subproblem may be stationary while the original bounds are
    // infeasible. Return to the outer dual update without a zero-step search.
    _fp_res->merit = merit;
    const bool stationary_al = _enable_auglag && auglag_inner_converged() &&
        _fp_res->step_length <= 16 * std::numeric_limits<double>::epsilon() *
                (1 + _xtrj.norm() + _utrj.norm());
    if (should_stop() || stationary_al)
    {
        report_result(*_fp_res);
        return true;
    }

    // Linearization residuals, needed by the second-order correction: the
    // trial evaluations below overwrite the constraint values.
    // Compatible with the augmented Lagrangian: the correction only changes
    // constraint and defect residuals, and the AL multipliers and penalty
    // are updated after acceptance.
    const bool soc = _soc_enabled && _enable_line_search && !_use_it_filter &&
        !_rti;
    std::vector<Eigen::VectorXd> h_lin, d_lin;
    if (soc)
    {
        h_lin.resize(_N + 1);
        d_lin.resize(_N);
        for (int i = 0; i <= _N; ++i)
        {
            h_lin[i] = _constraint[i].h();
            if (i < _N)
            {
                d_lin[i] = _dyn[i].d;
            }
        }
    }

    // Without line search, a finite full step is judged once (step check)
    // and rejected outright, instead of being shortened.
    bool step_rejected = false;

    // Adaptive regularization: the quadratic model predicts the merit
    // reduction -(a m' + a^2/2 d'Hd) at step a (the linearized violation
    // falls linearly), with H the unregularized cost Hessian. Computed
    // before the trials: a second-order correction replaces the step.
    const bool adaptive = _adaptive_regularization && _enable_line_search;
    const double curvature = adaptive ? compute_cost_curvature() : 0.;

    // Collision step control: no item (e.g. a sphere pair) may close more
    // than tau * (max(d, 0) + allowance) in one step, so a step cannot pass
    // through geometry the quadratic model does not see. The first trial is
    // capped; trials are also checked on their actual distances below.
    _fp_res->collision_alpha_max = std::numeric_limits<double>::infinity();
    _fp_res->collision_node = _fp_res->collision_query = -1;
    _fp_res->collision_cost.clear();
    _fp_res->collision_rejections = 0;
    const bool collision_step = _collision_step_tau > 0 && !_batched_costs.empty();
    if (collision_step)
    {
        const auto limit = collision_step_limit(_fp_res->collision_cost);
        _fp_res->collision_alpha_max = limit.alpha;
        _fp_res->collision_node = limit.node;
        _fp_res->collision_query = limit.query;
        if (limit.alpha < alpha)
        {
            alpha = limit.alpha;
        }
        else
        {
            _fp_res->collision_cost.clear();
        }
    }

    // run line search
    while (alpha >= alpha_min)
    {
        // run forward pass
        try
        {
            forward_pass(alpha);
        }
        catch (const ilqr::EvaluationError &)
        {
            // Without line search, still back off nonfinite trials in RTI:
            // a controller must not stop on one bad step.
            if (!_enable_line_search && !_rti)
            {
                throw;
            }
            _fp_res->accepted = false;
            _fp_accepted = 0;
            alpha *= step_reduction_factor;
            continue;
        }

        // compute merit
        _fp_res->merit =
            compute_merit_value(mu_f, mu_c, _fp_res->cost, _fp_res->defect_norm,
                                _fp_res->constraint_violation);

        // Shifted AL costs can lose a few ulps when subtracting the dual
        // constant. Do not turn roundoff at an inner optimum into repeated
        // line-search failures and ever-increasing Hessian regularization.
        const double merit_roundoff = _enable_auglag ? 16 *
                std::numeric_limits<double>::epsilon() * (1 + std::abs(merit))
                                                     : 0;
        if (_use_it_filter)
        {
            // evaluate filter
            IterateFilter::Pair test_pair;
            test_pair.f = _fp_res->cost;
            test_pair.h = _fp_res->defect_norm + _fp_res->constraint_violation;
            _fp_res->accepted = _it_filt.add(test_pair);
        }
        else
        {
            // evaluate Armijo's condition
            _fp_res->accepted = _fp_res->merit <=
                merit + eta * alpha * merit_der + merit_roundoff;
        }

        if (adaptive)
        {
            _fp_res->actual_reduction = merit - _fp_res->merit;
            _fp_res->predicted_reduction =
                -(alpha * merit_der + .5 * alpha * alpha * curvature);
            _fp_res->model_agreement = _fp_res->predicted_reduction > 0
                ? _fp_res->actual_reduction / _fp_res->predicted_reduction
                : std::numeric_limits<double>::quiet_NaN();
        }

        if (_enable_auglag && std::abs(alpha * merit_der) <= merit_roundoff &&
            std::abs(_fp_res->merit - merit) <= merit_roundoff)
        {
            _fp_res->accepted = true;
        }

        // Violation ceiling (as in filter methods): from a nearly feasible
        // start the merit weight comes from multipliers of rows not yet
        // active, and a long step can land deep inside geometry the
        // linearization does not see.
        if (_fp_res->accepted && hpipm_step() &&
            _fp_res->constraint_violation + _fp_res->defect_norm >
                _ocp_qp_violation_ceiling)
        {
            _fp_res->accepted = false;
        }

        if (_fp_res->accepted && collision_step &&
            !collision_step_admissible(_fp_res->xtrj))
        {
            _fp_res->accepted = false;
            ++_fp_res->collision_rejections;
        }

        // if full step ok, we can reduce regularization
        if (_fp_res->accepted)
        {
            ++_fp_accepted;
        }

        if (alpha < _step_length / 4.)
        {
            _fp_accepted = 0;
        }

        // Without line search the step is not shortened to protect the
        // whole horizon (in RTI only the first input is applied). A
        // nonfinite trial would poison the next linearization, so it backs
        // off like a failed line search. A finite one is judged trust-region
        // style by its actual vs first-order predicted merit reduction, and
        // the regularization adapts to how well the model predicted. A merit
        // increase rejects the step offline; in RTI the step is still taken:
        // the kept warm start's first input was computed for another state,
        // so applying it violates the dynamics, which is worse.
        if (!_enable_line_search)
        {
            _fp_res->accepted = std::isfinite(_fp_res->merit);
            if (_fp_res->accepted && _step_check)
            {
                const double actual = merit - _fp_res->merit;
                const double predicted = -alpha * merit_der;
                _fp_res->actual_reduction = actual;
                _fp_res->predicted_reduction = predicted;
                const double tolerance = merit_roundoff +
                    16 * std::numeric_limits<double>::epsilon() *
                        (1 + std::abs(merit));
                if (actual < -tolerance && !_rti)
                {
                    _fp_res->accepted = false;
                    step_rejected = true;
                }
                else
                {
                    const double ratio = predicted > 0 ? actual / predicted
                        : actual < -tolerance       ? -1.
                                                    : 1.;
                    if (ratio > .75)
                    {
                        reduce_regularization();
                    }
                    else if (ratio < .25)
                    {
                        increase_regularization();
                    }
                }
            }
        }

        // invoke user defined callback
        report_result(*_fp_res);

        // The correction removes the trial infeasibility (to second order)
        // at about the same cost, so it can only rescue the step if the
        // trial cost alone passes the Armijo test.
        const bool soc_useful =
            _fp_res->cost <= merit + eta * alpha * merit_der + merit_roundoff;
        if (!_fp_res->accepted && soc && soc_useful &&
            alpha == _step_length &&
            second_order_correction(merit, merit_der, mu_f, mu_c, h_lin,
                                    d_lin))
        {
            if (!collision_step || collision_step_admissible(_fp_res->xtrj))
            {
                ++_fp_accepted;
                break;
            }
            _fp_res->accepted = false;
            ++_fp_res->collision_rejections;
        }

        if (_fp_res->accepted || step_rejected)
        {
            break;
        }

        // reduce step size and try again
        alpha *= step_reduction_factor;
    }

    if (!_fp_res->accepted)
    {
        // The next iteration linearizes the accepted trajectory. Its merit
        // baseline must describe that trajectory, not the last rejected trial.
        _fp_res->xtrj = _xtrj;
        _fp_res->utrj = _utrj;
        _fp_res->cost = compute_cost(_xtrj, _utrj);
        _fp_res->constraint_violation = compute_constr(_xtrj, _utrj);
        _fp_res->defect_norm = compute_defect(_xtrj, _utrj);
        _fp_res->bound_violation = compute_bound_penalty(_xtrj, _utrj);
        _fp_res->alpha = 0;
        _fp_res->merit = merit;
        report_result(*_fp_res);
        if (!_rti && _print_level >= 1)
        {
            std::cout << "[ilqr] line search failed, increasing "
                         "regularization..\n";
        }
        increase_regularization();
        _fp_accepted = 0;
        return false;
    }

    if (adaptive)
    {
        // Levenberg-Marquardt style, on the accepted trial (possibly
        // corrected). Backtracking alone does not raise the regularization:
        // the line search already shortened the step. A good full step
        // releases it by a whole growth factor, so it does not linger.
        const double actual = merit - _fp_res->merit;
        const double predicted =
            -(_fp_res->alpha * merit_der +
              .5 * _fp_res->alpha * _fp_res->alpha * curvature);
        const double tolerance = 16 * std::numeric_limits<double>::epsilon() *
            (1 + std::abs(merit));
        if (predicted > tolerance)
        {
            const double ratio = actual / predicted;
            _fp_res->model_agreement = ratio;
            if (ratio > .75 && _fp_res->alpha == _step_length)
            {
                _hxx_reg /= _hxx_reg_growth_factor;
                if (_hxx_reg < 1e-9)
                {
                    _hxx_reg = 0;
                }
                _hxx_reg = std::max(_hxx_reg, _hxx_reg_base);
            }
            else if (ratio < .25)
            {
                increase_regularization();
            }
        }
        _fp_accepted = 0;
    }
    else if (_enable_line_search && _fp_res->alpha > 0.1)
    {
        reduce_regularization();
        _fp_accepted = 0;
    }

    _xtrj = _fp_res->xtrj;
    _utrj = _fp_res->utrj;

    // save result in history
    _fp_res_history.push_back(*_fp_res);

    // note: we should update the lag mult at the solution
    // by including the dx part

    return true;
}

void IterativeLQR::reset_iterate_filter()
{
    _it_filt.clear();
    IterateFilter::Pair test_pair;
    test_pair.f = std::numeric_limits<double>::lowest();
    test_pair.h = _fp_res->defect_norm + _fp_res->constraint_violation;
    test_pair.h = std::max(1e2 * test_pair.h, 1e3);
}

bool IterativeLQR::should_stop()
{

    const double constraint_violation_threshold =
        _constraint_violation_threshold;
    const double defect_norm_threshold = _defect_norm_threshold;
    const double merit_der_threshold = _merit_der_threshold;
    const double step_length_threshold = _step_length_threshold;

    TIC(should_stop);

    // first, evaluate feasibility
    if (_fp_res->constraint_violation > constraint_violation_threshold)
    {
        return false;
    }

    if (_fp_res->defect_norm > defect_norm_threshold)
    {
        return false;
    }

    if (_enable_auglag &&
        (_fp_res->bound_violation > constraint_violation_threshold ||
         !auglag_dual_converged()))
    {
        return false;
    }

    // here we're feasible

    // exit if merit function directional derivative (normalized)
    // is too close to zero
    if (std::fabs(_fp_res->merit_der) <
        merit_der_threshold * (1 + std::abs(_fp_res->merit)))
    {
        if (!_rti && _print_level >= 1)
        {
            std::cout << "exiting due to small merit derivative \n";
        }
        return true;
    }

    // exit if step size (normalized) is too short
    if (_fp_res->step_length < step_length_threshold * (1 + _utrj.norm()))
    {
        if (!_rti && _print_level >= 1)
        {
            std::cout << "exiting due to small control increment \n";
        }
        return true;
    }

    return false;
}

bool IterativeLQR::second_order_correction(
    double merit, double merit_der, double mu_f, double mu_c,
    const std::vector<Eigen::VectorXd> &h_lin,
    const std::vector<Eigen::VectorXd> &d_lin)
{
    TIC(second_order_correction);

    // Trial residuals at z (+) p: the defects of the last compute_defect and
    // the constraint values of the last compute_constr.
    std::vector<Eigen::VectorXd> d_trial(_N), h_trial(_N + 1);
    for (int i = 0; i < _N; ++i)
    {
        d_trial[i] = _tmp[i].defect;
    }
    for (int i = 0; i <= _N; ++i)
    {
        h_trial[i] = _constraint[i].h();
    }

    // Saved state, restored if the corrected step is rejected.
    const Eigen::MatrixXd dx = _dx, du = _du, lam_x = _lam_x;
    const auto lam_g = _lam_g;
    const auto bp_res = _bp_res;
    const auto value = _value;
    const double bound_multiplier_max = _bound_multiplier_max;
    const double hxx_reg = _hxx_reg;

    // The LQ step satisfies J p = -c(z), so the corrected subproblem
    // J p_soc + c(z + p) - J p = 0 has residual c(z) + c(z + p).
    for (int i = 0; i < _N; ++i)
    {
        _dyn[i].d = d_lin[i] + d_trial[i];
    }
    for (int i = 0; i <= _N; ++i)
    {
        if (h_lin[i].size() == h_trial[i].size() && h_lin[i].size() > 0)
        {
            _constraint[i].setH(h_lin[i] + h_trial[i]);
        }
    }

    bool accepted = false;
    try
    {
        backward_pass();
        if (_hxx_reg == hxx_reg)
        {
            forward_pass(_step_length);
            _fp_res->used_correction = true;
            _fp_res->merit = compute_merit_value(
                mu_f, mu_c, _fp_res->cost, _fp_res->defect_norm,
                _fp_res->constraint_violation);
            accepted = _fp_res->merit <=
                merit + _line_search_accept_ratio * _step_length * merit_der;
            _fp_res->accepted = accepted;
            report_result(*_fp_res);
            _fp_res->used_correction = false;
        }
    }
    catch (const ilqr::EvaluationError &)
    {
        accepted = false;
    }

    // The linearization residuals stay those of z.
    for (int i = 0; i < _N; ++i)
    {
        _dyn[i].d = d_lin[i];
    }
    for (int i = 0; i <= _N; ++i)
    {
        _constraint[i].setH(h_lin[i]);
    }

    // Multipliers, gains and value function belong to the subproblem at z:
    // they set the next merit weights and the stopping test.
    _lam_x = lam_x;
    _lam_g = lam_g;
    _bp_res = bp_res;
    _value = value;
    _bound_multiplier_max = bound_multiplier_max;
    _hxx_reg = hxx_reg;
    if (!accepted)
    {
        _dx = dx;
        _du = du;
    }
    return accepted;
}
