#include <array>
#include "horizon/codegen_function.h"
#include "ilqr/casadi_function.h"
#include "ilqr/ilqr_impl.h"
#include <cstdlib>
#include <cxxabi.h>
#include <sstream>

thread_local utils::Timer::TocCallback on_timer_toc = [](const char *, double)
{
};

template <class V> std::type_info const &var_type(V const &v)
{
    return std::visit(
        [](auto &&x) -> decltype(auto)
        {
            return typeid(x);
        },
        v);
}

template <typename T>
T value_or(const IterativeLQR::OptionDict &opt, std::string key, T dfl)
{
    auto it = opt.find(key);

    if (it == opt.end())
    {
        return dfl;
    }

    try
    {
        return std::get<T>(it->second);
    }
    catch (std::bad_variant_access &e)
    {
        throw std::runtime_error(
            std::string("bad type '") +
            abi::__cxa_demangle(var_type(it->second).name(), 0, 0, 0) +
            "' for parameter '" + key + "': expected " +
            abi::__cxa_demangle(typeid(T).name(), 0, 0, 0));
    }
}

void set_param_inputs(
    std::shared_ptr<std::map<std::string, Eigen::MatrixXd>> params, int k,
    casadi_utils::WrappedFunction &f)

{
    for (int i = 2; i < f.function().n_in(); i++)
    {
        VecConstRef p_i_k = params->at(f.function().name_in(i)).col(k);
        THROW_NAN(p_i_k);
        f.setInput(i, p_i_k);
#ifdef HORIZON_VERBOSE
        std::cout << "setting param " << f.function().name_in(i)
                  << " to function " << f.function().name() << " at time " << k
                  << " with value = " << p_i_k.transpose() << "\n";
#endif
    }
}

IterativeLQR::IterativeLQR(cs::Function fdyn, int N, OptionDict opt,
                           std::shared_ptr<const ilqr::StateSpace> space)
    : _space(space ? std::move(space)
                   : std::make_shared<ilqr::EuclideanSpace>(fdyn.size1_in(0))),
      _ns(fdyn.size1_in(0)), _nx(_space->tangentSize()), _nu(fdyn.size1_in(1)),
      _N(N > 0 ? N : throw std::invalid_argument("horizon must be positive")),
      _step_length(1.0), _hxx_reg(0.0), _hxx_reg_growth_factor(1e3),
      _line_search_accept_ratio(1e-4), _alpha_min(1e-3), _svd_threshold(1e-6),
      _constraint_violation_threshold(1e-6), _defect_norm_threshold(1e-6),
      _merit_der_threshold(1e-3), _step_length_threshold(1e-9),
      _cost(N + 1, IntermediateCost(_ns, _nu)),
      _constraint(N + 1, Constraint(_ns, _nu)),
      _value(N + 1, ValueFunction(_nx)), _dyn(N, Dynamics(_nx, _nu)),
      _bp_res(N, BackwardPassResult(_nx, _nu)),
      _constraint_to_go(std::make_unique<ConstraintToGo>(_nx, _nu)),
      _fp_res(std::make_unique<ForwardPassResult>(_ns, _nu, _N)),
      _lam_g(_N + 1), _tmp(_N), _fp_accepted(0), _th_exit(false)
{
    if (_space->stateSize() != _ns || _nx <= 0 || _nx > _ns ||
        fdyn.n_out() < 1 || fdyn.size1_out(0) != _ns || fdyn.size2_out(0) != 1)
    {
        throw std::invalid_argument(
            "dynamics and state-space dimensions disagree");
    }
    for (int k = 0; k <= _N; ++k)
    {
        _cost[k].space = _space;
        _cost[k].scale = k < _N ? 1.0 / _N : 1.0;
    }
    for (auto &c : _constraint)
    {
        c.space = _space;
    }
    _inequality.resize(_N + 1);
    _soft_inequality.resize(_N + 1);
    for (auto *list : {&_inequality, &_soft_inequality})
    {
        for (auto &ineq : *list)
        {
            ineq = std::make_unique<Constraint>(_ns, _nu);
            ineq->space = _space;
        }
    }
    _ineq_lb.resize(_N + 1);
    _ineq_ub.resize(_N + 1);
    _soft_lb.resize(_N + 1);
    _soft_ub.resize(_N + 1);
    _soft_l1.resize(_N + 1);
    _soft_l2.resize(_N + 1);
    _fp_res->defect_values.setZero(_nx, _N);
    // set options _hxx_reg_base
    _verbose = value_or(opt, "ilqr.verbose", 0);
    _log = value_or(opt, "ilqr.log", 0);
    _compatibility_diagnostics =
        value_or(opt, "ilqr.compatibility_diagnostics", std::string("once"));
    if (_compatibility_diagnostics != "off" &&
        _compatibility_diagnostics != "once" &&
        _compatibility_diagnostics != "verbose")
    {
        throw std::invalid_argument(
            "ilqr.compatibility_diagnostics must be off, once, or verbose");
    }
    _rti = value_or(opt, "ilqr.rti", 0);
    {
        const auto backend =
            value_or<std::string>(opt, "ilqr.initial_state_qp", "");
        if (!backend.empty() && backend != "none")
        {
            ilqr::QpSettings settings;
            settings.tolerance =
                value_or(opt, "ilqr.initial_state_qp_tolerance",
                         std::numeric_limits<double>::quiet_NaN());
            settings.max_iterations =
                value_or(opt, "ilqr.initial_state_qp_max_iter", 0);
            _qp_solver = ilqr::makeQpSolver(backend, settings);
            _qp_info.backend = backend;
        }
        _qp_regularization =
            value_or(opt, "ilqr.initial_state_qp_regularization", 1e-9);
    }
    _step_length = value_or(opt, "ilqr.step_length", 1.0);

    _enable_auglag = value_or(opt, "ilqr.enable_auglag", 0);
    _rho_base = value_or(opt, "ilqr.rho_base", _enable_auglag ? 1.0 : 0.0);
    _rho = _rho_base;
    _rho_growth_factor = value_or(opt, "ilqr.rho_growth_factor", 10.0);
    _rho_max = value_or(opt, "ilqr.rho_max", 1e8);
    _auglag_progress_ratio = value_or(opt, "ilqr.auglag_progress_ratio", 0.5);
    _auglag_inner_tolerance =
        value_or(opt, "ilqr.auglag_inner_tolerance", 1e-10);
    _auglag_adaptive = value_or(opt, "ilqr.auglag_adaptive_tolerances", 1);
    if (!std::isfinite(_rho) || _rho < 0 ||
        (_enable_auglag &&
         (_rho <= 0 || !std::isfinite(_rho_growth_factor) ||
          _rho_growth_factor <= 1 || !std::isfinite(_rho_max) ||
          _rho_max < _rho ||
          !(_auglag_progress_ratio > 0 && _auglag_progress_ratio < 1) ||
          !std::isfinite(_auglag_inner_tolerance) ||
          _auglag_inner_tolerance <= 0)))
    {
        throw std::invalid_argument(
            "invalid augmented Lagrangian penalty options");
    }
    _globalization = value_or<std::string>(opt, "ilqr.globalization", "legacy");
    if (_globalization != "legacy" && _globalization != "lm_merit" &&
        _globalization != "filter_sqp")
    {
        throw std::invalid_argument(
            "ilqr.globalization must be legacy, lm_merit, or filter_sqp");
    }
    for (auto &dynamics : _dyn)
    {
        dynamics.defect_jacobian = _globalization != "legacy";
    }
    _damping = value_or(opt, "ilqr.globalization_damping", 1e-3);
    _stationarity_threshold =
        value_or(opt, "ilqr.stationarity_threshold", 1e-6);
    if (!std::isfinite(_damping) || _damping < 1e-12 || _damping > 1e12 ||
        !std::isfinite(_stationarity_threshold) || _stationarity_threshold <= 0)
    {
        throw std::invalid_argument(
            "invalid globalization damping or stationarity tolerance");
    }
    _use_kkt_solver = value_or(opt, "ilqr.use_kkt_solver", 0);
    {
        const auto step_solver = value_or<std::string>(
            opt, "ilqr.step_solver", _use_kkt_solver ? "kkt" : "riccati");
        if (step_solver == "kkt")
        {
            _use_kkt_solver = true;
        }
        else if (step_solver == "hpipm")
        {
            if (_use_kkt_solver)
            {
                throw std::invalid_argument(
                    "ilqr.use_kkt_solver contradicts ilqr.step_solver = hpipm");
            }
            if (_globalization != "legacy" || _enable_auglag || _rti)
            {
                throw std::invalid_argument(
                    "ilqr.step_solver = hpipm needs the legacy globalization, "
                    "no augmented Lagrangian (bounds are hard QP rows) and "
                    "no RTI");
            }
            if (_qp_solver)
            {
                throw std::invalid_argument(
                    "ilqr.initial_state_qp is part of ilqr.step_solver = hpipm");
            }
            // bounds are hard rows of the QP: no bound penalty in the cost
            _rho = _rho_base = 0;
            ilqr::OcpQpSettings settings;
            settings.mode =
                value_or<std::string>(opt, "ilqr.hpipm.mode", settings.mode);
            settings.tolerance =
                value_or(opt, "ilqr.hpipm.tolerance", settings.tolerance);
            settings.max_iterations =
                value_or(opt, "ilqr.hpipm.max_iter", settings.max_iterations);
            settings.regularization = value_or(opt, "ilqr.hpipm.regularization",
                                               settings.regularization);
            settings.warm_start =
                value_or(opt, "ilqr.hpipm.warm_start", int(settings.warm_start));
            // ilqr.hpipm.arg.<name>: HPIPM interior-point arguments
            const std::string prefix = "ilqr.hpipm.arg.";
            for (const auto &[key, value] : opt)
            {
                if (key.rfind(prefix, 0) != 0)
                {
                    continue;
                }
                const double *real = std::get_if<double>(&value);
                const int *integer = std::get_if<int>(&value);
                if (!real && !integer)
                {
                    throw std::invalid_argument(key + " must be a number");
                }
                settings.arguments[key.substr(prefix.size())] =
                    real ? *real : *integer;
            }
            _ocp_qp_screening = value_or(opt, "ilqr.hpipm.screening",
                                         _ocp_qp_screening);
            _ocp_qp_eliminate =
                value_or(opt, "ilqr.hpipm.eliminate", int(_ocp_qp_eliminate));
            _ocp_qp_elastic =
                value_or(opt, "ilqr.hpipm.elastic", _ocp_qp_elastic);
            if (!(_ocp_qp_elastic >= 0) || !std::isfinite(_ocp_qp_elastic))
            {
                throw std::invalid_argument(
                    "ilqr.hpipm.elastic must be finite and nonnegative");
            }
            _ocp_qp_violation_limit = value_or(
                opt, "ilqr.hpipm.violation_limit", _ocp_qp_violation_limit);
            if (!(_ocp_qp_violation_limit > 0))
            {
                throw std::invalid_argument(
                    "ilqr.hpipm.violation_limit must be positive");
            }
            if (!(_ocp_qp_screening > 0))
            {
                throw std::invalid_argument(
                    "ilqr.hpipm.screening must be positive (inf: off)");
            }
            _ocp_qp_solver = ilqr::makeOcpQpSolver("hpipm", settings);
            _ocp_qp_info.backend = "hpipm";
        }
        else if (step_solver != "riccati")
        {
            throw std::invalid_argument(
                "ilqr.step_solver must be riccati, kkt or hpipm");
        }
    }

    _hxx_reg = value_or(opt, "ilqr.hxx_reg", 0.0);
    _hxx_reg_initial = _hxx_reg;
    _hxx_reg_base = value_or(opt, "ilqr.hxx_reg_base", 0.0);
    _hxx_reg_growth_factor = value_or(opt, "ilqr.hxx_reg_growth_factor", 1e3);
    _huu_reg = value_or(opt, "ilqr.huu_reg", 0.0);
    _kkt_reg = value_or(opt, "ilqr.kkt_reg", 0.0);
    _line_search_accept_ratio =
        value_or(opt, "ilqr.line_search_accept_ratio", 1e-4);
    _alpha_min = value_or(opt, "ilqr.alpha_min", 1e-3);
    _slope_check = value_or(opt, "ilqr.slope_check", 0);
    _collision_step_tau = value_or(opt, "ilqr.collision_step_tau", 0.);
    _collision_step_allowance =
        value_or(opt, "ilqr.collision_step_allowance", .005);
    if (!(_collision_step_tau >= 0 && _collision_step_tau <= 1) ||
        !(_collision_step_allowance >= 0) ||
        !std::isfinite(_collision_step_allowance))
    {
        throw std::invalid_argument(
            "ilqr.collision_step_tau must be in [0, 1] and "
            "ilqr.collision_step_allowance finite and nonnegative");
    }
    _svd_threshold = value_or(opt, "ilqr.svd_threshold", 1e-6);
    _constraint_violation_threshold =
        value_or(opt, "ilqr.constraint_violation_threshold", 1e-6);
    _defect_norm_threshold = value_or(opt, "ilqr.defect_norm_threshold", 1e-6);
    _merit_der_threshold = value_or(opt, "ilqr.merit_der_threshold", 1e-3);
    _step_length_threshold = value_or(opt, "ilqr.step_length_threshold", 1e-9);
    _closed_loop_forward_pass =
        value_or(opt, "ilqr.closed_loop_forward_pass", 1);
    _codegen_workdir =
        value_or<std::string>(opt, "ilqr.codegen_workdir", "/tmp");
    _codegen_enabled = value_or(opt, "ilqr.codegen_enabled", 0);
    _enable_line_search = value_or(opt, "ilqr.enable_line_search", 1);
    _step_check = value_or(opt, "ilqr.step_check", 1);

    _it_filt.beta = value_or(opt, "ilqr.filter_beta", 0.99);
    _it_filt.gamma = value_or(opt, "ilqr.filter_gamma", 0.20);
    _use_it_filter = value_or(opt, "ilqr.use_filter", 0);
    _soc_enabled = value_or(opt, "ilqr.second_order_correction", 0);
    _sparse_dynamics = value_or(opt, "ilqr.sparse_dynamics", 0);
    _constraint_gn_weight = value_or(opt, "ilqr.constraint_gn_weight", 0.0);
    _constraint_gn_gradient = value_or(opt, "ilqr.constraint_gn_gradient", 0);
    if (!std::isfinite(_constraint_gn_weight) || _constraint_gn_weight < 0)
    {
        throw std::invalid_argument(
            "ilqr.constraint_gn_weight must be finite and nonnegative");
    }
    const auto merit_weights =
        value_or<std::string>(opt, "ilqr.merit_weights", "global");
    if (merit_weights != "global" && merit_weights != "node")
    {
        throw std::invalid_argument(
            "ilqr.merit_weights must be global or node");
    }
    _node_merit_weights = merit_weights == "node";
    if (_node_merit_weights && _globalization != "legacy")
    {
        throw std::invalid_argument(
            "ilqr.merit_weights = node requires the legacy globalization");
    }
    if (auto it = opt.find("ilqr.exact_residual_hessian"); it != opt.end())
    {
        std::visit(
            [this](const auto &value)
            {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, std::string>)
                {
                    std::stringstream names(value);
                    for (std::string name; std::getline(names, name, ',');)
                    {
                        name.erase(0, name.find_first_not_of(" \t"));
                        name.erase(name.find_last_not_of(" \t") + 1);
                        if (!name.empty())
                        {
                            _exact_residual_names.insert(name);
                        }
                    }
                }
                else
                {
                    _exact_residual_all = value != 0;
                }
            },
            it->second);
    }

    auto decomp_type_str =
        value_or<std::string>(opt, "ilqr.constr_decomp_type", "qr");
    _constr_decomp_type = str_to_decomp_type(decomp_type_str);

    decomp_type_str = value_or<std::string>(opt, "ilqr.kkt_decomp_type", "lu");
    _kkt_decomp_type = str_to_decomp_type(decomp_type_str);

    int n_threads = value_or(opt, "ilqr.n_threads", 0);

    // initialize hxx from base value
    _hxx_reg = std::max(_hxx_reg_base, _hxx_reg);

    // construct param map
    _param_map = std::make_shared<ParameterMapPtr::element_type>();

    // set dynamics
    auto fdyn_jac = Dynamics::Jacobian(fdyn);
    cs::Function local_dynamics;
    if (!dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
    {
        local_dynamics = ilqr::compileLocalDerivatives(
            fdyn, *_space, ilqr::LocalDerivativeKind::Dynamics);
    }

    // codegen if needed
    if (_codegen_enabled)
    {
        fdyn = utils::codegen(fdyn, _codegen_workdir);
        fdyn_jac = utils::codegen(fdyn_jac, _codegen_workdir);
        if (!local_dynamics.is_null())
        {
            local_dynamics = utils::codegen(local_dynamics, _codegen_workdir);
        }
    }

    for (auto &d : _dyn)
    {
        d.f = fdyn;
        d.df = fdyn_jac;
        if (!local_dynamics.is_null())
        {
            d.local = local_dynamics;
        }
        d.param = _param_map;
        d.space = _space;
    }

    // create dynamics parameters
    add_param_to_map(fdyn);

    // initialize trajectories
    _xtrj.resize(_ns, _N + 1);
    for (int k = 0; k <= _N; ++k)
    {
        _space->neutral(_xtrj.col(k));
    }
    _utrj.setZero(_nu, _N);
    _lam_x.setZero(_nx, _N);
    _lam_bound_x.setZero(_ns, _N + 1);
    _lam_bound_u.setZero(_nu, _N);
    _dx.setZero(_nx, _N + 1);
    _du.setZero(_nu, _N);

    // initialize bounds
    _x_lb.setConstant(_ns, _N + 1, -inf);
    _x_ub.setConstant(_ns, _N + 1, inf);
    _u_lb.setConstant(_nu, _N, -inf);
    _u_ub.setConstant(_nu, _N, inf);

    // add auglag cost
    for (int i = 0; i < _N + 1; i++)
    {
        int ui = std::min(i, _N - 1);
        auto al = std::make_shared<BoundAuglagCostEntity>(
            _N, _x_lb.col(i), _x_ub.col(i), _u_lb.col(ui), _u_ub.col(ui));

        al->setRho(_rho);

        _auglag_cost.push_back(al);

        _cost[i].addCost(al);
    }

    // create node evaluation contexts and register the bound costs
    updateIndices();

    // worker threads
    if (n_threads > 0)
    {
        init_thread_pool(n_threads);
    }
}

void IterativeLQR::setStateBounds(const Eigen::MatrixXd &lb,
                                  const Eigen::MatrixXd &ub)
{
    if ((lb.cols() == 1 || ub.cols() == 1) && (_N + 1) > 1)
    {
        Eigen::MatrixXd lower =
            lb.cols() == 1 ? lb.replicate(1, _N + 1).eval() : lb;
        Eigen::MatrixXd upper =
            ub.cols() == 1 ? ub.replicate(1, _N + 1).eval() : ub;
        setStateBounds(lower, upper);
        return;
    }
    if (_x_lb.rows() != lb.rows() || _x_lb.cols() != lb.cols() ||
        _x_ub.rows() != ub.rows() || _x_ub.cols() != ub.cols())
    {
        throw std::invalid_argument("state bound size mismatch");
    }

    TIC(setStateBounds);

    if ((lb.array().isNaN() || ub.array().isNaN() ||
         (lb.array() > ub.array()) || (lb.array() == inf) ||
         (ub.array() == -inf))
            .any())
    {
        throw std::invalid_argument("invalid state bounds");
    }
    for (int k = 0; k <= _N; ++k)
    {
        for (int j = 0; j < _ns; ++j)
        {
            if (lb(j, k) != _x_lb(j, k) || ub(j, k) != _x_ub(j, k))
            {
                _auglag_cost[k]->resetStateMultiplier(j);
                _lam_bound_x(j, k) = 0;
            }
        }
    }
    _x_lb = lb;
    _x_ub = ub;
}

void IterativeLQR::setInputBounds(const Eigen::MatrixXd &lb,
                                  const Eigen::MatrixXd &ub)
{
    if ((lb.cols() == 1 || ub.cols() == 1) && (_N) > 1)
    {
        Eigen::MatrixXd lower =
            lb.cols() == 1 ? lb.replicate(1, _N).eval() : lb;
        Eigen::MatrixXd upper =
            ub.cols() == 1 ? ub.replicate(1, _N).eval() : ub;
        setInputBounds(lower, upper);
        return;
    }
    if (_u_lb.rows() != lb.rows() || _u_lb.cols() != lb.cols() ||
        _u_ub.rows() != ub.rows() || _u_ub.cols() != ub.cols())
    {
        throw std::invalid_argument("input bound size mismatch");
    }

    if ((lb.array().isNaN() || ub.array().isNaN() ||
         (lb.array() > ub.array()) || (lb.array() == inf) ||
         (ub.array() == -inf))
            .any())
    {
        throw std::invalid_argument("invalid input bounds");
    }
    for (int k = 0; k < _N; ++k)
    {
        for (int j = 0; j < _nu; ++j)
        {
            if (lb(j, k) != _u_lb(j, k) || ub(j, k) != _u_ub(j, k))
            {
                _auglag_cost[k]->resetInputMultiplier(j);
                _lam_bound_u(j, k) = 0;
            }
        }
    }
    _u_lb = lb;
    _u_ub = ub;
}

void IterativeLQR::setCost(std::vector<int> indices,
                           const casadi::Function &inter_cost)
{
    validateIndices(indices);
    // add parameters to param_map
    add_param_to_map(inter_cost);

    // create cost entity
    auto c = std::make_shared<IntermediateCostEntity>();

    // initialize constraint value map
    _cost_values[inter_cost.name()].setConstant(
        _N + 1, std::numeric_limits<double>::quiet_NaN());

    // add to map
    _cost_map[inter_cost.name()] = c;

    // set param map
    c->param = _param_map;

    // set indices
    c->indices = indices;

    // set cost and derivatives
    auto cost = inter_cost;
    auto grad = IntermediateCostEntity::Gradient(inter_cost);
    auto hess = IntermediateCostEntity::Hessian(grad);

    // codegen if required (we skip it for quadratic costs)
    if (_codegen_enabled)
    {
        cost = utils::codegen(cost, _codegen_workdir);
        grad = utils::codegen(grad, _codegen_workdir);
        hess = utils::codegen(hess, _codegen_workdir);
    }

    c->setCost(cost, grad, hess);
    if (!dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
    {
        auto local = ilqr::compileLocalDerivatives(
            inter_cost, *_space, ilqr::LocalDerivativeKind::ExactScalar);
        if (!local.is_null())
        {
            local = IntermediateCostEntity::LocalBlocks(local, _nx, _nu, false);
            c->local = _codegen_enabled
                ? utils::codegen(local, _codegen_workdir)
                : local;
        }
    }

    if (_verbose)
    {
        std::cout << "adding cost '" << inter_cost << "' at k = ";
    }

    for (int k : indices)
    {
        if (k > _N || k < 0)
        {
            throw std::invalid_argument("wrong intermediate cost node index");
        }

        if (_verbose)
        {
            std::cout << k << " ";
        }
    }

    if (_verbose)
    {
        std::cout << "\n";
    }
    updateIndices();
}

void IterativeLQR::setResidual(std::vector<int> indices,
                               const casadi::Function &residual)
{
    validateIndices(indices);
    // add parameters to param_map
    add_param_to_map(residual);

    // create cost entity
    auto c = std::make_shared<IntermediateCostEntity>();
    c->gauss_newton = true;

    //    _cost_values[residual.name()].setConstant(_N,
    //    std::numeric_limits<double>::quiet_NaN());

    // add to map
    _cost_map[residual.name()] = c;

    // set param map
    c->param = _param_map;

    // set indices
    c->indices = indices;

    // set cost and derivatives
    auto res = residual;
    auto jac = IntermediateResidualEntity::Jacobian(res);

    // codegen if required (we skip it for quadratic costs)
    if (_codegen_enabled)
    {
        res = utils::codegen(res, _codegen_workdir);
        jac = utils::codegen(jac, _codegen_workdir);
    }

    // local syms to evaluate residual and jacobian
    auto x_mx = casadi::MX::sym("x", _ns);
    auto u_mx = casadi::MX::sym("u", _nu);
    std::vector<casadi::MX> vars = {x_mx, u_mx};
    std::vector<std::string> var_names = {"x", "u"};

    for (int i = 2; i < residual.n_in(); i++)
    {
        vars.push_back(
            casadi::MX::sym(residual.name_in(i), residual.size1_in(i)));

        var_names.push_back(residual.name_in(i));
    }

    // compute res, Jx, Ju
    auto r = res(vars)[0];
    auto J = jac(vars);
    auto &Jx = J[0];
    auto &Ju = J[1];

    // functions
    auto mul = [](auto a, auto b)
    {
        return casadi::MX::mtimes(a, b);
    };

    auto cost_fn =
        casadi::Function(residual.name() + "_cost", vars,
                         {0.5 * casadi::MX::sumsqr(r)}, var_names, {"f"});

    auto grad_fn = casadi::Function(residual.name() + "_grad", vars,
                                    {mul(Jx.T(), r), mul(Ju.T(), r)}, var_names,
                                    {"grad_x", "grad_u"});

    auto hess_fn =
        casadi::Function(residual.name() + "_gn_hess", vars,
                         {mul(Jx.T(), Jx), mul(Ju.T(), Ju), mul(Ju.T(), Jx)},
                         var_names, {"hess_x_x", "hess_u_u", "hess_u_x"});

    c->setCost(cost_fn, grad_fn, hess_fn);
    if (!dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
    {
        auto local = ilqr::compileLocalDerivatives(
            residual, *_space, ilqr::LocalDerivativeKind::GaussNewton);
        if (!local.is_null())
        {
            local = IntermediateCostEntity::LocalBlocks(local, _nx, _nu, true);
            c->local = _codegen_enabled
                ? utils::codegen(local, _codegen_workdir)
                : local;
        }
    }

    _cost_values[residual.name() + "_cost"].setConstant(
        _N + 1, std::numeric_limits<double>::quiet_NaN());

    if (_verbose)
    {
        std::cout << "adding residual '" << residual << "' at k = ";
    }

    for (int k : indices)
    {
        if (k > _N || k < 0)
        {
            throw std::invalid_argument("wrong intermediate cost node index");
        }

        if (_verbose)
        {
            std::cout << k << " ";
        }
    }

    if (_verbose)
    {
        std::cout << "\n";
    }
    updateIndices();
}

void IterativeLQR::setFinalCost(const casadi::Function &final_cost)
{
    setCost(std::vector<int>{_N}, final_cost);
}

void IterativeLQR::setConstraint(std::vector<int> indices,
                                 const casadi::Function &inter_constraint,
                                 std::vector<Eigen::VectorXd> target_values)
{
    validateIndices(indices);
    if (!target_values.empty() && target_values.size() != indices.size())
    {
        throw std::invalid_argument(
            "one constraint target is required per node");
    }
    auto c = make_constraint_entity(inter_constraint);
    const int constr_dim = inter_constraint.size1_out(0);

    // add to map
    _constr_map[inter_constraint.name()] = c;

    // initialize constraint value map
    _constr_values[inter_constraint.name()].setConstant(
        constr_dim, _N + 1, std::numeric_limits<double>::quiet_NaN());

    // set indices
    c->indices = indices;

    if (_verbose)
    {
        std::cout << "adding constraint '" << inter_constraint << "' at k = ";
    }

    for (size_t i = 0; i < indices.size(); i++)
    {
        const int k = indices[i];

        if (k > _N || k < 0)
        {
            throw std::invalid_argument(
                "wrong intermediate constraint node index");
        }

        if (target_values.size() > 0)
        {
            if (target_values[i].size() != constr_dim ||
                !target_values[i].allFinite())
            {
                throw std::invalid_argument(
                    "constraint target size or value invalid");
            }
            c->targets[k] = target_values[i];
        }

        if (_verbose)
        {
            std::cout << k << " ";
        }
    }

    if (_verbose)
    {
        std::cout << "\n";
    }
    updateIndices();
}

std::shared_ptr<IterativeLQR::ConstraintEntity>
IterativeLQR::make_constraint_entity(const casadi::Function &inter_constraint)
{
    // add parameters to param_map
    add_param_to_map(inter_constraint);

    auto c = std::make_shared<ConstraintEntity>();
    const int constr_dim = inter_constraint.size1_out(0);

    // set param map
    c->param = _param_map;

    auto ic_fn = inter_constraint;
    auto ic_jac = ConstraintEntity::Jacobian(inter_constraint);

    if (_codegen_enabled)
    {
        ic_fn = utils::codegen(ic_fn, _codegen_workdir);
        ic_jac = utils::codegen(ic_jac, _codegen_workdir);
    }

    c->setConstraint(ic_fn, ic_jac);
    if (!dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
    {
        auto local = ilqr::compileLocalDerivatives(
            inter_constraint, *_space, ilqr::LocalDerivativeKind::Jacobian);
        if (!local.is_null())
        {
            c->local = _codegen_enabled
                ? utils::codegen(local, _codegen_workdir)
                : local;
            c->nativeC.setZero(constr_dim, _nx);
            c->nativeD.setZero(constr_dim, _nu);
        }
    }
    return c;
}

void IterativeLQR::setInequalityConstraint(std::vector<int> indices,
                                           const casadi::Function &constraint,
                                           const Eigen::VectorXd &lb,
                                           const Eigen::VectorXd &ub)
{
    registerInequality(constraint.name(), make_constraint_entity(constraint),
                       std::move(indices), lb, ub);
}

void IterativeLQR::registerInequality(const std::string &name,
                                      std::shared_ptr<ConstraintEntity> entity,
                                      std::vector<int> indices,
                                      const Eigen::VectorXd &lb,
                                      const Eigen::VectorXd &ub)
{
    if (hpipm_step())
    {
        validateIndices(indices);
    }
    else if (indices.size() != 1 || indices[0] < 0 || indices[0] > 1)
    {
        throw std::invalid_argument(
            "inequality constraints are supported on node 0 or node 1 only, "
            "or on any nodes with ilqr.step_solver = hpipm");
    }
    const int dim = entity->C().rows();
    if (lb.size() != dim || ub.size() != dim ||
        !(lb.array() <= ub.array()).all())
    {
        throw std::invalid_argument(
            "inequality bounds must match the constraint size, lb <= ub");
    }
    entity->indices = indices;
    InequalityEntry entry;
    entry.entity = std::move(entity);
    entry.lb = lb;
    entry.ub = ub;
    entry.nodes = std::move(indices);
    // re-registration (new bounds or nodes) keeps the softness
    if (auto it = _ineq_map.find(name); it != _ineq_map.end())
    {
        entry.soft_l1 = it->second.soft_l1;
        entry.soft_l2 = it->second.soft_l2;
    }
    _ineq_map[name] = std::move(entry);
    _constr_values[name].setConstant(dim, _N + 1,
                                     std::numeric_limits<double>::quiet_NaN());
    updateIndices();
}

void IterativeLQR::setInequalitySoftness(const std::string &name, double l1,
                                         double l2)
{
    auto batched = std::find_if(_batched_ineq.begin(), _batched_ineq.end(),
                                [&](const BatchedInequality &r)
                                { return r.name == name; });
    auto it = _ineq_map.find(name);
    if (it == _ineq_map.end() && batched == _batched_ineq.end())
    {
        throw std::invalid_argument("no inequality named '" + name + "'");
    }
    if (!(l1 >= 0 && l2 >= 0 && std::isfinite(l1) && std::isfinite(l2)))
    {
        throw std::invalid_argument(
            "inequality softness weights must be finite and nonnegative");
    }
    if ((l1 > 0 || l2 > 0) && !hpipm_step())
    {
        throw std::invalid_argument(
            "soft inequalities need ilqr.step_solver = hpipm");
    }
    if (batched != _batched_ineq.end())
    {
        batched->soft_l1 = l1;
        batched->soft_l2 = l2;
        return;
    }
    it->second.soft_l1 = l1;
    it->second.soft_l2 = l2;
    updateIndices();
}

void IterativeLQR::setFinalConstraint(const casadi::Function &final_constraint)
{
    setConstraint({_N}, final_constraint);
}

void IterativeLQR::setStateRegularization(double value)
{
    if (!std::isfinite(value) || value < 0)
    {
        throw std::invalid_argument("state regularization must be finite and non-negative");
    }
    _hxx_reg = _hxx_reg_base = _hxx_reg_initial = value;
}

void IterativeLQR::setIndices(const std::string &f_name,
                              const std::vector<int> &indices)
{
    validateIndices(indices);
    if (_log)
    {
        std::cout << "setting new indices to " << f_name << ": \n";
        for (auto i : indices)
        {
            std::cout << i << " ";
        }
        std::cout << "\n";
    }

    auto cost_it = _cost_map.find(f_name);

    if (cost_it != _cost_map.end())
    {
        cost_it->second->indices = indices;
        return;
    }

    auto constr_it = _constr_map.find(f_name);

    if (constr_it != _constr_map.end())
    {
        constr_it->second->indices = indices;
        return;
    }

    if (_ineq_map.count(f_name))
    {
        if (hpipm_step())
        {
            validateIndices(indices);
        }
        else if (indices.size() != 1 || indices[0] < 0 || indices[0] > 1)
        {
            throw std::invalid_argument(
                "inequality constraint '" + f_name +
                "' is supported on node 0 or node 1 only");
        }
        auto &entry = _ineq_map.at(f_name);
        entry.nodes = indices;
        entry.entity->indices = indices;
        return;
    }

    throw std::runtime_error(f_name +
                             " is not defined in the problem formulation \n");
}

void IterativeLQR::updateIndices()
{
    _evaluation_contexts.resize(_N + 1);
    for (auto &context : _evaluation_contexts)
    {
        context = std::make_shared<ilqr::EvaluationContext>();
        std::function<void(const ilqr::StateSpace &)> register_space =
            [&](const auto &space)
        {
            context->diagnostics->registerIdentity(&space);
            if (auto product = dynamic_cast<const ilqr::ProductSpace *>(&space))
            {
                for (const auto &component : product->components())
                {
                    register_space(*component);
                }
            }
        };
        register_space(*_space);
    }
    for (int k = 0; k <= _N; ++k)
    {
        _cost[k].geometry = _constraint[k].geometry =
            _evaluation_contexts[k]->geometry;
        if (k < _N)
        {
            _dyn[k].geometry = _evaluation_contexts[k]->geometry;
        }
    }
    for (int k = 0; k < _N; ++k)
    {
        _evaluation_contexts[k]->diagnostics->registerIdentity(&_dyn[k],
                                                               &_dyn.front());
        if (_dyn[k].native)
        {
            _dyn[k].native->function->setEvaluationContext(
                _evaluation_contexts[k]);
            auto &w = *_dyn[k].native;
            w.function->registerDiagnostics(
                *_evaluation_contexts[k]->diagnostics, w.spec.function.get());
            if (auto graph = dynamic_cast<ilqr::StageTangentLinearization *>(
                    w.function.get()))
            {
                graph->prepareStage(*_space, _nu);
            }
        }
    }
    // Synchronize batch slots before cloning entities for the new nodes.
    for (auto &[name, cost] : _cost_map)
    {
        cost->synchronizeIndices(_N);
    }
    // clear costs
    for (auto &c : _cost)
    {
        c.clear();
    }

    // set costs with updated indices
    for (auto &item : _cost_map)
    {
        for (int i : item.second->indices)
        {
            auto clone = item.second->clone();
            _evaluation_contexts[i]->diagnostics->registerIdentity(
                clone.get(), item.second.get());
            if (_compatibility_diagnostics != "off")
            {
                if (auto symbolic =
                        std::dynamic_pointer_cast<IntermediateCostEntity>(
                            clone);
                    symbolic && !symbolic->local.is_valid() &&
                    !dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
                {
                    _evaluation_contexts[i]->diagnostics->record(
                        clone.get(), ilqr::CompatibilityKind::LocalCompilation);
                }
            }
            if (auto managed =
                    std::dynamic_pointer_cast<ManagedCostEntity>(clone))
            {
                auto &w = *managed->workspace;
                w.function->setEvaluationContext(_evaluation_contexts[i]);
                w.function->registerDiagnostics(
                    *_evaluation_contexts[i]->diagnostics,
                    w.spec.function.get());
                if (auto graph =
                        dynamic_cast<ilqr::StageTangentLinearization *>(
                            w.function.get()))
                {
                    graph->prepareStage(*_space, _nu);
                }
                if (_compatibility_diagnostics != "off" &&
                    !w.local.is_valid() &&
                    dynamic_cast<ilqr::SymbolicStageSource *>(
                        w.function.get()) &&
                    !dynamic_cast<ilqr::SymbolicStageSource *>(w.function.get())
                         ->symbolicStage()
                         .is_null() &&
                    !dynamic_cast<const ilqr::EuclideanSpace *>(_space.get()))
                {
                    _evaluation_contexts[i]->diagnostics->record(
                        w.function.get(),
                        ilqr::CompatibilityKind::LocalCompilation);
                }
            }
            _cost[i].addCost(std::move(clone));
        }
    }

    // add auglag
    for (size_t i = 0; i < _auglag_cost.size(); i++)
    {
        _cost[i].addCost(_auglag_cost[i]);
    }

    // clear constraints;
    for (auto &c : _constraint)
    {
        c.clear();
    }

    // set constraints with updated indices
    // A node's own copy of a constraint, bound to that node's evaluation context.
    auto node_clone = [this](const ConstraintEntity::Ptr &original, int i)
    {
        auto clone = original->clone();
        _evaluation_contexts[i]->diagnostics->registerIdentity(clone.get(),
                                                               original.get());
        if (clone->native)
        {
            auto &w = *clone->native;
            w.function->setEvaluationContext(_evaluation_contexts[i]);
            w.function->registerDiagnostics(
                *_evaluation_contexts[i]->diagnostics, w.spec.function.get());
            if (auto graph = dynamic_cast<ilqr::StageTangentLinearization *>(
                    w.function.get()))
            {
                graph->prepareStage(*_space, _nu);
            }
        }
        return clone;
    };

    for (auto &item : _constr_map)
    {
        for (int i : item.second->indices)
        {
            _constraint[i].addConstraint(node_clone(item.second, i));
        }
    }

    // inequalities, hard and soft rows per node
    for (int node = 0; node <= _N; ++node)
    {
        auto &hard = *_inequality[node];
        auto &soft = *_soft_inequality[node];
        for (auto *ineq : {&hard, &soft})
        {
            ineq->clear();
            ineq->geometry = _evaluation_contexts[node]->geometry;
        }
        std::vector<double> lb, ub, slb, sub, l1, l2;
        auto append = [](std::vector<double> &to, const Eigen::VectorXd &v)
        { to.insert(to.end(), v.data(), v.data() + v.size()); };
        for (auto &item : _ineq_map)
        {
            const auto &entry = item.second;
            if (std::find(entry.nodes.begin(), entry.nodes.end(), node) ==
                entry.nodes.end())
            {
                continue;
            }
            if (entry.soft())
            {
                soft.addConstraint(node_clone(entry.entity, node));
                append(slb, entry.lb);
                append(sub, entry.ub);
                l1.insert(l1.end(), entry.lb.size(), entry.soft_l1);
                l2.insert(l2.end(), entry.lb.size(), entry.soft_l2);
            }
            else
            {
                hard.addConstraint(node_clone(entry.entity, node));
                append(lb, entry.lb);
                append(ub, entry.ub);
            }
        }
        auto vec = [](std::vector<double> &v)
        { return Eigen::Map<Eigen::VectorXd>(v.data(), v.size()); };
        _ineq_lb[node] = vec(lb);
        _ineq_ub[node] = vec(ub);
        _soft_lb[node] = vec(slb);
        _soft_ub[node] = vec(sub);
        _soft_l1[node] = vec(l1);
        _soft_l2[node] = vec(l2);
    }
}

std::vector<ilqr::CompatibilityCounter>
IterativeLQR::compatibilitySummary() const
{
    std::map<std::pair<const void *, ilqr::CompatibilityKind>,
             ilqr::CompatibilityCounter>
        totals;
    if (_compatibility_diagnostics == "off")
    {
        return {};
    }
    for (const auto &context : _evaluation_contexts)
    {
        for (const auto &counter : context->diagnostics->summary())
        {
            auto [it, inserted] = totals.try_emplace(
                std::make_pair(counter.identity, counter.kind), counter);
            if (!inserted)
            {
                it->second.count += counter.count;
            }
        }
    }
    std::vector<ilqr::CompatibilityCounter> result;
    for (auto &[key, counter] : totals)
    {
        result.push_back(std::move(counter));
    }
    return result;
}
void IterativeLQR::reportCompatibility()
{
    if (_compatibility_diagnostics == "off")
    {
        return;
    }
    for (const auto &counter : compatibilitySummary())
    {
        const auto key = std::make_pair(counter.identity, counter.kind);
        if (_compatibility_diagnostics == "verbose" ||
            !_reported_compatibility.count(key))
        {
            std::cerr << "iLQR compatibility [" << counter.identity
                      << "]: " << counter.reason << " (count=" << counter.count
                      << ")\n";
        }
        _reported_compatibility[key] = true;
    }
}

void IterativeLQR::printState() const
{
    std::cout << "\n========== iLQR STATE (N=" << _N << ") ==========\n";

    std::cout << "--- COSTS ---\n";
    for (const auto &[name, entity] : _cost_map)
    {
        std::cout << "  [cost] " << name << " | indices: [";
        for (size_t i = 0; i < entity->indices.size(); ++i)
        {
            std::cout << entity->indices[i];
            if (i + 1 < entity->indices.size())
            {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }

    std::cout << "--- CONSTRAINTS ---\n";
    for (const auto &[name, entity] : _constr_map)
    {
        std::cout << "  [constr] " << name << " | indices: [";
        for (size_t i = 0; i < entity->indices.size(); ++i)
        {
            std::cout << entity->indices[i];
            if (i + 1 < entity->indices.size())
            {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }

    std::cout << "--- INPUT BOUNDS (ulb/uub non-inf columns) ---\n";
    for (int col = 0; col < _u_lb.cols(); ++col)
    {
        bool any_bounded = false;
        for (int row = 0; row < _u_lb.rows(); ++row)
        {
            if (_u_lb(row, col) != -std::numeric_limits<double>::infinity() ||
                _u_ub(row, col) != std::numeric_limits<double>::infinity())
            {
                any_bounded = true;
                break;
            }
        }
        if (any_bounded)
        {
            std::cout << "  col " << col << ": lb=["
                      << _u_lb.col(col).transpose() << "] ub=["
                      << _u_ub.col(col).transpose() << "]\n";
        }
    }

    // std::cout << "--- PARAMETERS ---\n";
    // for (const auto& [name, mat] : *_param_map)
    // {
    //     std::cout << "  [param] " << name
    //               << " | size: " << mat.rows() << "x" << mat.cols() << "\n";
    // }

    std::cout << "==========================================\n\n";
}

void IterativeLQR::setParameterValue(
    const std::string &pname, const Eigen::MatrixXd &value,
    const std::vector<int> &indices) // default = empty -> update all columns
{
    auto it = _param_map->find(pname);
    if (it == _param_map->end())
    {
        std::cout << "undefined parameter name '" << pname << "' \n";
        return;
    }

    Eigen::MatrixXd &param = it->second;

    if (indices.empty())
    {
        // update all columns
        if (value.rows() != param.rows() || value.cols() != param.cols())
        {
            std::ostringstream oss;
            oss << "parameter '" << pname << "' has wrong size: expected "
                << param.rows() << "x" << param.cols() << " != " << value.rows()
                << "x" << value.cols();
            throw std::invalid_argument(oss.str());
        }
        param = value;
    }
    else
    {
        // update only selected columns
        if (value.rows() != param.rows() || value.cols() != indices.size())
        {
            std::ostringstream oss;
            oss << "parameter '" << pname << "' has wrong size: expected "
                << param.rows() << "x" << indices.size()
                << " != " << value.rows() << "x" << value.cols();
            throw std::invalid_argument(oss.str());
        }

        for (size_t k = 0; k < indices.size(); ++k)
        {
            int col = indices[k];
            if (col < 0 || col >= param.cols())
            {
                std::ostringstream oss;
                oss << "column index " << col
                    << " out of bounds for parameter '" << pname << "' with "
                    << param.cols() << " columns";
                throw std::out_of_range(oss.str());
            }
            param.col(col) = value.col(k);
        }
    }
}

Eigen::MatrixXd
IterativeLQR::getParameterValue(const std::string &pname,
                                const std::vector<int> &indices) const
{
    auto it = _param_map->find(pname);
    if (it == _param_map->end())
    {
        std::ostringstream oss;
        oss << "undefined parameter name '" << pname << "'";
        throw std::invalid_argument(oss.str());
    }

    const Eigen::MatrixXd &param = it->second;

    if (indices.empty())
    {
        // return the full matrix
        return param;
    }
    else
    {
        // return only selected columns
        Eigen::MatrixXd result(param.rows(), indices.size());
        for (size_t k = 0; k < indices.size(); ++k)
        {
            int col = indices[k];
            if (col < 0 || col >= param.cols())
            {
                std::ostringstream oss;
                oss << "column index " << col
                    << " out of bounds for parameter '" << pname << "' with "
                    << param.cols() << " columns";
                throw std::out_of_range(oss.str());
            }
            result.col(k) = param.col(col);
        }
        return result;
    }
}

void IterativeLQR::fixInitialState(const Eigen::VectorXd &x0)
{
    if (x0.size() != _ns || !x0.allFinite())
    {
        throw std::invalid_argument("invalid fixed initial state");
    }
    Eigen::MatrixXd lower = _x_lb, upper = _x_ub;
    lower.col(0) = upper.col(0) = x0;
    setStateBounds(lower, upper);
    setInitialState(x0);
}

void IterativeLQR::setInitialState(const Eigen::VectorXd &x0)
{
    if (x0.size() != _ns)
    {
        throw std::invalid_argument("wrong initial state length");
    }

    _xtrj.col(0) = x0;
}

void IterativeLQR::setStateInitialGuess(const Eigen::MatrixXd &x0)
{
    if (x0.cols() == 1 && (_N + 1) > 1)
    {
        setStateInitialGuess(x0.replicate(1, _N + 1).eval());
        return;
    }

    if (x0.rows() != _xtrj.rows())
    {
        throw std::invalid_argument("wrong initial guess rows");
    }

    if (x0.cols() != _xtrj.cols())
    {
        throw std::invalid_argument("wrong initial guess cols");
    }

    _xtrj = x0;
}

void IterativeLQR::setInputInitialGuess(const Eigen::MatrixXd &u0)
{
    if (u0.cols() == 1 && (_N) > 1)
    {
        setInputInitialGuess(u0.replicate(1, _N).eval());
        return;
    }

    if (u0.rows() != _utrj.rows())
    {
        throw std::invalid_argument("wrong initial guess rows");
    }

    if (u0.cols() != _utrj.cols())
    {
        throw std::invalid_argument("wrong initial guess cols");
    }

    _utrj = u0;
}

void IterativeLQR::setIterationCallback(const CallbackType &cb)
{
    _iter_cb = cb;
}

const Eigen::MatrixXd &IterativeLQR::getStateTrajectory() const
{
    return _xtrj;
}

const Eigen::MatrixXd &IterativeLQR::getInputTrajectory() const
{
    return _utrj;
}

const utils::ProfilingInfo &IterativeLQR::getProfilingInfo() const
{
    return _prof_info;
}

const std::vector<IterativeLQR::ForwardPassResult> &
IterativeLQR::getIterationHistory() const
{
    return _fp_res_history;
}

const std::map<std::string, Eigen::MatrixXd> &
IterativeLQR::getConstraintsValues() const
{
    return _constr_values;
}

const std::map<std::string, Eigen::VectorXd> &
IterativeLQR::getCostsValues() const
{
    return _cost_values;
}

const IterativeLQR::ForwardPassResult &IterativeLQR::getIterationResult() const
{
    return *_fp_res;
}

bool IterativeLQR::solve(int max_iter)
{
    for (const auto &name : _exact_residual_names)
    {
        const auto it = _cost_map.find(name);
        const auto *managed = it == _cost_map.end()
            ? nullptr
            : dynamic_cast<const ManagedCostEntity *>(it->second.get());
        if (!managed || !managed->residual)
        {
            throw std::invalid_argument("exact_residual_hessian: '" + name +
                                        "' is not a native residual cost");
        }
    }
    // Profiling and iteration history cover this solve only: accumulating
    // across solves grows without bound in receding-horizon use (one solve
    // per control tick, each history entry holding full trajectories).
    {
        std::lock_guard<std::mutex> lock(_prof_mutex);
        _prof_info.timings.clear();
    }
    _fp_res_history.clear();
    {
        InitialStateQpInfo fresh;
        fresh.backend = _qp_info.backend;
        _qp_info = fresh;
        OcpQpInfo fresh_ocp;
        fresh_ocp.backend = _ocp_qp_info.backend;
        _ocp_qp_info = fresh_ocp;
    }
    // Thread-local callback prevents independent solvers overwriting each
    // other's profiling destination. Worker callbacks use the same mutex.
    on_timer_toc = [this](const char *name, double usec)
    {
        std::lock_guard<std::mutex> lock(_prof_mutex);
        _prof_info.record(name, usec);
    };
    struct ResetTimer
    {
        ~ResetTimer()
        {
            on_timer_toc = [](const char *, double)
            {
            };
        }
    } reset_timer;
    _fp_res->derivative_evaluations = _fp_res->value_evaluations = 0;
    _fp_res->xtrj = _xtrj;
    _fp_res->utrj = _utrj;
    // set cost value and constraint violation *before* the forward pass
    _fp_res->cost = compute_cost(_xtrj, _utrj);
    _fp_res->constraint_violation = compute_constr(_xtrj, _utrj);
    _fp_res->defect_norm = compute_defect(_xtrj, _utrj);
    _fp_res->bound_violation = compute_bound_penalty(_xtrj, _utrj);

    _ocp_qp_violation_ceiling =
        std::max(10 * (_fp_res->constraint_violation + _fp_res->defect_norm),
                 _ocp_qp_violation_limit);
    _auglag_previous_violation = std::numeric_limits<double>::infinity();
    auglag_reset_tolerances();
    // clear filter
    _it_filt.clear();

    _global_filter.clear();
    _global_mu = 0;
    _global_inner_stationarity =
        std::max(_stationarity_threshold, std::sqrt(_auglag_inner_tolerance));
    _filter_violation_limit = std::max(
        10 * (_fp_res->constraint_violation + _fp_res->defect_norm), 1.0);
    if (_globalization != "legacy" && (!_enable_line_search || _rti))
    {
        throw std::invalid_argument(
            "new globalization requires line search and non-RTI mode");
    }
    // reset counters
    _fp_accepted = 0;

    // solve
    for (int i = 0; i < max_iter; i++)
    {
        TIC(solve);

        _fp_res->iter = i;

        // compute linear-quadratic mdoel
        linearize_quadratize();

        if (_globalization != "legacy")
        {
            prepareGlobalization();
            if (_fp_res->constraint_violation <=
                    _constraint_violation_threshold &&
                _fp_res->defect_norm <= _defect_norm_threshold &&
                _global_model->stationarity <=
                    std::max(
                        _stationarity_threshold,
                        _enable_auglag ? _global_inner_stationarity *
                                (1 + std::sqrt(std::abs(_global_model->cost)))
                                       : 0.))
            {
                _fp_res->step_length = 0;
                _fp_res->merit_der = 0;
                _fp_res->merit =
                    _global_model->cost + _global_mu * _global_model->violation;
                _fp_res->rho = _rho;
                if (auglag_update())
                {
                    _global_inner_stationarity =
                        std::max(_stationarity_threshold,
                                 .1 * _global_inner_stationarity);
                    _global_filter.clear();
                    continue;
                }
                if (_global_model->stationarity <= _stationarity_threshold &&
                    should_stop())
                {
                    if (_enable_auglag)
                    {
                        auglag_update_multipliers();
                    }
                    _fp_res->accepted = true;
                    _fp_res->acceptance_reason = "stationary";
                    _fp_res->predicted_reduction = _fp_res->actual_reduction =
                        0;
                    report_result(*_fp_res);
                    _fp_res_history.push_back(*_fp_res);
                    return true;
                }
            }
            if (!globalizationStep())
            {
                return false;
            }
            continue;
        }

        // solve kkt
        if (_use_kkt_solver)
        {
            kkt_solve();
        }
        else if (hpipm_step())
        {
            if (!ocp_qp_solve())
            {
                if (_verbose)
                {
                    std::cout << "[ilqr] no usable QP solution ("
                              << _ocp_qp_info.last_status
                              << "), keeping the trajectory\n";
                }
                return false;
            }
        }
        else
        {
            try
            {
                backward_pass();
            }
            catch (const ilqr::RegularizationLimit &)
            {
                // No positive definite Hessian at the regularization limit.
                // Keep the current trajectory (the last accepted one, or the
                // RTI warm start) and report failure.
                if (_verbose)
                {
                    std::cout << "[ilqr] no positive definite Hessian, "
                                 "keeping the trajectory\n";
                }
                return false;
            }
        }

        // if line search failed, go directly
        // to next iteration
        try
        {
            if (!line_search(i))
            {
                continue;
            }
        }
        catch (const ilqr::RegularizationLimit &)
        {
            // Rejected steps drove the regularization to its limit: the
            // trajectory is still the last accepted one.
            std::cout << "[ilqr] regularization limit reached, stopping\n";
            return false;
        }

        // if the auglag approximation needs to be
        // updated, skip termination conditions
        if (auglag_update())
        {
            continue;
        }

        // if termination criteria fulfilled,
        // exit and report success
        if (should_stop())
        {
            if (_enable_auglag)
            {
                auglag_update_multipliers();
            }
            return true;
        }
    }

    if (_globalization != "legacy")
    {
        _fp_res->acceptance_reason = "iteration_limit";
    }
    if (!_rti)
    {
        // Real-time iterations hit the limit by design on every call.
        std::cout << "max iteration reached \n";
    }

    return false;
}

void IterativeLQR::linearize_quadratize()
{
    TIC(linearize_quadratize);
    ++_fp_res->derivative_evaluations;
    prepareEvaluationBatches(_xtrj, _utrj, true);

    if (_th_pool.size() > 0)
    {
        linearize_quadratize_mt();
        reportCompatibility();
        return;
    }

    for (int i = 0; i < _N; i++)
    {
        TIC(linearize_quadratize_inner)
        linearize_quadratize_inner(i);
    }

    // handle final cost and constraint
    // Evaluate with the last control; the backward pass consumes only the
    // terminal state quadratic/constraint, ignoring terminal control
    // derivatives.
    ilqr::CompatibilityDiagnostics::Scope terminal_scope(
        _compatibility_diagnostics == "off"
            ? nullptr
            : _evaluation_contexts.back()->diagnostics.get());
    _cost.back().quadratize(state(_N), input(_N - 1),
                            _N); // note: input not used here!
    _constraint.back().linearize(
        state(_N), input(_N - 1),
        _N); // terminal control derivatives are ignored
    reportCompatibility();
}

void IterativeLQR::linearize_quadratize_inner(int i)
{
    ilqr::CompatibilityDiagnostics::Scope diagnostic_scope(
        _compatibility_diagnostics == "off"
            ? nullptr
            : _evaluation_contexts[i]->diagnostics.get());

    auto xi = state(i);
    auto ui = input(i);
    auto xnext = state(i + 1);

    _dyn[i].linearize(xi, ui, xnext, i);
    _constraint[i].linearize(xi, ui, i);
    _cost[i].quadratize(xi, ui, i);

    THROW_NAN(_dyn[i].A());
    THROW_NAN(_dyn[i].B());
    THROW_NAN(_dyn[i].d);

    THROW_NAN(_constraint[i].C());
    THROW_NAN(_constraint[i].D());
    THROW_NAN(_constraint[i].h());

    THROW_NAN(_cost[i].Q());
    THROW_NAN(_cost[i].R());
    THROW_NAN(_cost[i].P());
    THROW_NAN(_cost[i].r());
    THROW_NAN(_cost[i].q());
}

void IterativeLQR::linearize_quadratize_mt()
{
    parallel_for_nodes(
        [this](int i) { linearize_quadratize_inner(i); },
        [this]()
        {
            ilqr::CompatibilityDiagnostics::Scope terminal_scope(
                _compatibility_diagnostics == "off"
                    ? nullptr
                    : _evaluation_contexts.back()->diagnostics.get());
            _cost.back().quadratize(state(_N), input(_N - 1), _N);
            _constraint.back().linearize(state(_N), input(_N - 1), _N);
        });
}

void IterativeLQR::parallel_for_nodes(const std::function<void(int)> &task,
                                      const std::function<void()> &main_tail)
{
    if (_th_pool.empty())
    {
        for (int i = 0; i < _N; i++)
        {
            task(i);
        }
        if (main_tail)
        {
            main_tail();
        }
        return;
    }

    _th_exception = nullptr;
    _th_task = task;
    {
        // wake up workers
        std::unique_lock lg(_th_work_avail_mtx);
        ++_th_work_available_flag;
        _th_work_avail_cond.notify_all();
    }

    // do our part
    int istart = _th_pool.size() * (_N / _th_pool.size());

    try
    {
        for (int i = istart; i < _N; i++)
        {
            task(i);
        }
        if (main_tail)
        {
            main_tail();
        }
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(_th_work_done_mtx);
        if (!_th_exception)
        {
            _th_exception = std::current_exception();
        }
    }

    {
        // wait workers
        std::unique_lock lg(_th_work_done_mtx);
        _th_work_done_cond.wait(lg,
                                [this]()
                                {
                                    return _th_done_flag == _th_pool.size();
                                });
        _th_done_flag = 0;
    }
    _th_task = nullptr;
    if (_th_exception)
    {
        std::rethrow_exception(_th_exception);
    }
}

void IterativeLQR::linearize_quadratize_thread_main(int istart, int iend)
{
    on_timer_toc = [this](const char *name, double usec)
    {
        std::lock_guard<std::mutex> lock(_prof_mutex);
        _prof_info.record(name, usec);
    };
    int generation = 0;
    while (true)
    {
        {
            std::unique_lock lg1(_th_work_avail_mtx);
            _th_work_avail_cond.wait(
                lg1,
                [this, generation]()
                {
                    return _th_exit || _th_work_available_flag != generation;
                });
            if (_th_exit)
            {
                return;
            }
            generation = _th_work_available_flag;
        }

        try
        {
            for (int i = istart; i < iend; i++)
            {
                _th_task(i);
            }
        }
        catch (...)
        {
            std::lock_guard<std::mutex> lock(_th_work_done_mtx);
            if (!_th_exception)
            {
                _th_exception = std::current_exception();
            }
        }

        std::unique_lock lg2(_th_work_done_mtx);
        _th_done_flag++;
        _th_work_done_cond.notify_all();
    }
}

void IterativeLQR::report_result(const IterativeLQR::ForwardPassResult &fpres)
{
    if (!_iter_cb)
    {
        return;
    }

    // call iteration callback
    _iter_cb(fpres);
}

bool IterativeLQR::fixed_initial_state()
{
    return _x_lb.col(0).allFinite() && _x_ub.col(0).allFinite() &&
        (_x_lb.col(0).array() == _x_ub.col(0).array()).all();
}

IterativeLQR::DecompositionType
IterativeLQR::str_to_decomp_type(const std::string &dt_str)
{
    if (dt_str == "ldlt")
    {
        return Ldlt;
    }
    else if (dt_str == "qr")
    {
        return Qr;
    }
    else if (dt_str == "lu")
    {
        return Lu;
    }
    else if (dt_str == "cod")
    {
        return Cod;
    }
    else if (dt_str == "svd")
    {
        return Svd;
    }
    else
    {
        throw std::invalid_argument(
            "invalid value for option ilqr.decomp_type: select ldlt, qr, lu'");
    }
}

VecConstRef IterativeLQR::state(int i) const
{
    return _xtrj.col(i);
}

VecConstRef IterativeLQR::input(int i) const
{
    return _utrj.col(i);
}

MatConstRef IterativeLQR::gain(int i) const
{
    return _bp_res[i].Lu;
}

void IterativeLQR::init_thread_pool(int pool_size)
{
    pool_size = std::min(pool_size, _N);
    int n_th = pool_size;

    int nodes_per_th = _N / n_th;

    _th_done_flag = 0;
    _th_work_available_flag = 0;
    _th_exit = false;

    for (int k = 0; k < pool_size; k++)
    {
        auto th_func = [this, k, nodes_per_th]()
        {
            linearize_quadratize_thread_main(k * nodes_per_th,
                                             (k + 1) * nodes_per_th);
        };

        _th_pool.emplace_back(th_func);
    }
}

void IterativeLQR::add_param_to_map(const casadi::Function &f)
{
    // add parameters from this function
    for (int i = 2; i < f.n_in(); i++)
    {
        const int param_size = f.size1_in(i);

        // check if already exists
        if (_param_map->count(f.name_in(i)))
        {
            if (_param_map->at(f.name_in(i)).rows() != param_size)
            {
                throw std::invalid_argument("parameter dimension conflict: " +
                                            f.name_in(i));
            }
            continue;
        }

        // add to map
        (*_param_map)[f.name_in(i)].setConstant(
            param_size, _N + 1, std::numeric_limits<double>::quiet_NaN());

        if (_verbose)
        {
            std::cout << "adding parameter '" << f.name_in(i) << "', "
                      << "size = " << param_size << "\n";
        }
    }
}

const Eigen::MatrixXd &IterativeLQR::Dynamics::A() const
{
    return localA;
}

const Eigen::MatrixXd &IterativeLQR::Dynamics::B() const
{
    return localB;
}

IterativeLQR::Dynamics::Dynamics(int nx, int)
{
    d.setZero(nx);
}

Eigen::Ref<const Eigen::VectorXd>
IterativeLQR::Dynamics::integrate(VecConstRef x, VecConstRef u, int k)
{
    TIC(integrate_dynamics_inner);

    if (native)
    {
        native->setInput(x, u, k, param);
        native->function->evaluate(native->z, native->value);
        return native->value;
    }

    f.setInput(0, x);
    f.setInput(1, u);
    set_param_inputs(param, k, f);
    f.call();
    return f.getOutput(0);
}

void IterativeLQR::Dynamics::linearize(VecConstRef x, VecConstRef u,
                                       VecConstRef xnext, int k)
{
    TIC(linearize_dynamics_inner);

    bool tangent_output = false;
    if (native)
    {
        native->setInput(x, u, k, param);
        auto *local =
            dynamic_cast<ilqr::TangentDynamics *>(native->function.get());
        if (native->local.is_valid())
        {
            // The symbolic retraction does not enforce the state-space domain.
            gap.resize(space->tangentSize());
            space->difference(x, x, gap);
            native->evaluateLocal();
            localA = native->localJac.leftCols(space->tangentSize());
            localB = native->localJac.rightCols(u.size());
            tangent_output = true;
        }
        else if (local && &local->stateSpace() == space.get())
        {
            const int nt = space->tangentSize();
            native->localJac.resize(nt,
                                    local->tangentInputSpace().tangentSize());
            local->valueAndTangentOutputLinearization(native->z, native->value,
                                                      native->localJac);
            localA = native->localJac.leftCols(nt);
            localB = native->localJac.middleCols(nt, u.size());
            tangent_output = true;
        }
        else if (auto *graph = dynamic_cast<ilqr::StageTangentLinearization *>(
                     native->function.get());
                 graph && graph->hasStageTangentOutput(*space, u.size()))
        {
            const int nt = space->tangentSize();
            const ilqr::StageGeometry access(*space, x, geometry.get());
            native->localJac.resize(nt, nt + u.size());
            graph->valueAndStageTangentOutputLinearization(
                native->z, *space, u.size(), access, native->value,
                native->localJac);
            localA = native->localJac.leftCols(nt);
            localB = native->localJac.rightCols(u.size());
            tangent_output = true;
        }
        else
        {
            const ilqr::StageGeometry access(*space, x, geometry.get());
            native->linearizeLocal(space.get(), access, u.size());
            localA = native->localJac.leftCols(space->tangentSize());
            localB = native->localJac.rightCols(u.size());
        }
    }
    else if (local.is_valid())
    {
        // Validate the base state without constructing an ambient Jacobian.
        gap.resize(space->tangentSize());
        space->difference(x, x, gap);
        local.setInput(0, x);
        local.setInput(1, u);
        set_param_inputs(param, k, local);
        local.call();
        localA = local.getOutput(1).leftCols(space->tangentSize());
        localB = local.getOutput(1).rightCols(u.size());
        tangent_output = true;
    }
    else
    {
        if (!dynamic_cast<const ilqr::EuclideanSpace *>(space.get()))
        {
            ilqr::CompatibilityDiagnostics::hit(
                this, ilqr::CompatibilityKind::LocalCompilation);
        }
        df.setInput(0, x);
        df.setInput(1, u);
        set_param_inputs(param, k, df);
        df.call();
        localA = df.getOutput(0);
        localB = df.getOutput(1);
    }
    VecConstRef prediction = native ? VecConstRef(native->value)
        : local.is_valid()          ? VecConstRef(local.getOutput(0).col(0))
                                    : integrate(x, u, k);
    const int nt = space->tangentSize();
    gap.resize(nt);
    if (dynamic_cast<const ilqr::EuclideanSpace *>(space.get()))
    {
        space->difference(xnext, prediction, gap);
        d = gap;
        return;
    }
    Dfrom.resize(nt, nt);
    Dto.resize(nt, nt);
    transport.resize(nt, nt);
    d.resize(nt);
    if (!native && !tangent_output)
    {
        Rx.resize(x.size(), nt);
        if (geometry)
        {
            Rx = geometry->retraction(*space, x);
        }
        else
        {
            space->retractionJacobian(x, Rx);
        }
    }
    if (tangent_output)
    {
        // Closed-form defect and transport: no difference Jacobians or solves.
        space->difference(xnext, prediction, gap);
        if (space->analyticalDefect(xnext, prediction, gap, d))
        {
            if (defect_jacobian)
            {
                space->differenceJacobians(xnext, prediction, Dfrom, Dto);
            }
            space->applyDefectTransport(xnext, prediction, gap, transport,
                                        localA, localB);
            return;
        }
    }
    space->linearizeDefect(xnext, prediction, gap, Dfrom, Dto, transport, d);
    if (tangent_output)
    {
        space->applyDefectTransport(xnext, prediction, gap, transport, localA,
                                    localB);
        return;
    }
    if (!tangent_output)
    {
        projection.resize(nt, x.size());
        projection = geometry
            ? geometry->projection(*space, prediction)
            : (space->tangentProjection(prediction, projection), projection);
        transport = (transport * projection).eval();
    }
    if (native || tangent_output)
    {
        localA = (transport * localA).eval();
    }
    else
    {
        localA = (transport * localA * Rx).eval();
    }
    localB = (transport * localB).eval();
}

void IterativeLQR::Dynamics::computeDefect(VecConstRef x, VecConstRef u,
                                           VecConstRef xnext, int k,
                                           Eigen::VectorXd &_d)
{
    TIC(compute_defect_inner)

    auto xint = integrate(x, u, k);
    _d.resize(space->tangentSize());
    space->difference(xnext, xint, _d);
}

void IterativeLQR::Dynamics::setDynamics(casadi::Function _f)
{
    f = _f;
    df = _f.factory("df", _f.name_in(), {"jac:f:x", "jac:f:u"});
}

casadi::Function IterativeLQR::Dynamics::Jacobian(const casadi::Function &f)
{
    auto df = f.factory("df", f.name_in(), {"jac:f:x", "jac:f:u"});
    return df;
}

IterativeLQR::BoundAuglagCostEntity::BoundAuglagCostEntity(
    int N, VecConstRef xlb, VecConstRef xub, VecConstRef ulb, VecConstRef uub)
    : _xlb(xlb), _xub(xub), _ulb(ulb), _uub(uub), _N(N)
{
    _r.setZero(ulb.size());
    _q.setZero(xlb.size());
    _xlam.setZero(xlb.size());
    _ulam.setZero(ulb.size());
}

void IterativeLQR::BoundAuglagCostEntity::setRho(double rho)
{
    _rho = rho;
}

namespace
{
// Eliminate the box slack: z = lambda + rho*(v - projection(v+lambda/rho)).
// z is negative on a lower bound, positive on an upper bound, and zero in
// the shifted inactive region. Equality bounds are handled by the QP.
double boundProjection(double v, double lb, double ub, double lam, double rho,
                       double &curvature)
{
    curvature = 0;
    if (rho == 0 || lb == ub)
    {
        return 0;
    }
    if (std::isfinite(ub))
    {
        const double upper = lam + rho * (v - ub);
        if (upper > 0)
        {
            curvature = rho;
            return upper;
        }
    }
    if (std::isfinite(lb))
    {
        const double lower = lam + rho * (v - lb);
        if (lower < 0)
        {
            curvature = rho;
            return lower;
        }
    }
    return 0;
}
} // namespace

double IterativeLQR::BoundAuglagCostEntity::evaluate(VecConstRef x,
                                                     VecConstRef u, int k)
{
    double value = 0;
    auto add =
        [&](VecConstRef v, VecConstRef lb, VecConstRef ub, VecConstRef lam)
    {
        if (_rho == 0)
        {
            return;
        }
        for (int j = 0; j < v.size(); ++j)
        {
            if (lb(j) == ub(j))
            {
                continue;
            }
            double curvature;
            const double z =
                boundProjection(v(j), lb(j), ub(j), lam(j), _rho, curvature);
            value += (z - lam(j)) * (z + lam(j)) / (2 * _rho);
        }
    };
    add(x, _xlb, _xub, _xlam);
    if (k < _N)
    {
        add(u, _ulb, _uub, _ulam);
    }
    return _cost_eval = value;
}

void IterativeLQR::BoundAuglagCostEntity::quadratize(VecConstRef x,
                                                     VecConstRef u, int k,
                                                     Eigen::MatrixXd &Q,
                                                     Eigen::MatrixXd &R,
                                                     Eigen::MatrixXd &P)
{
    evaluate(x, u, k);
    _q.setZero();
    _r.setZero();
    for (int j = 0; j < x.size(); ++j)
    {
        double curvature;
        _q(j) =
            boundProjection(x(j), _xlb(j), _xub(j), _xlam(j), _rho, curvature);
        Q(j, j) += curvature;
    }
    if (k < _N)
    {
        for (int j = 0; j < u.size(); ++j)
        {
            double curvature;
            _r(j) = boundProjection(u(j), _ulb(j), _uub(j), _ulam(j), _rho,
                                    curvature);
            R(j, j) += curvature;
        }
    }
}

std::string IterativeLQR::BoundAuglagCostEntity::getName()
{
    return "auglag_cost";
}

void IterativeLQR::BoundAuglagCostEntity::update_lam(VecConstRef x,
                                                     VecConstRef u, int k)
{
    double curvature;
    for (int j = 0; j < x.size(); ++j)
    {
        _xlam(j) =
            boundProjection(x(j), _xlb(j), _xub(j), _xlam(j), _rho, curvature);
    }
    if (k < _N)
    {
        for (int j = 0; j < u.size(); ++j)
        {
            _ulam(j) = boundProjection(u(j), _ulb(j), _uub(j), _ulam(j), _rho,
                                       curvature);
        }
    }
}

double IterativeLQR::BoundAuglagCostEntity::multiplierResidual(VecConstRef x,
                                                               VecConstRef u,
                                                               int k) const
{
    // Complementarity residual |c - P(c + lam / rho)|, in primal units so the
    // test stays attainable as rho grows: on an active bound z - lam =
    // rho * (v - ub), and a multiplier-relative measure would demand a
    // primal accuracy of tol / rho. The solver reports z on exit, which
    // satisfies the subproblem stationarity.
    double residual = 0, curvature;
    if (_rho == 0)
    {
        return residual;
    }
    auto check =
        [&](VecConstRef v, VecConstRef lb, VecConstRef ub, VecConstRef lam)
    {
        for (int j = 0; j < v.size(); ++j)
        {
            const double z =
                boundProjection(v(j), lb(j), ub(j), lam(j), _rho, curvature);
            residual = std::max(residual, std::abs(z - lam(j)) / _rho);
        }
    };
    check(x, _xlb, _xub, _xlam);
    if (k < _N)
    {
        check(u, _ulb, _uub, _ulam);
    }
    return residual;
}

VecConstRef IterativeLQR::BoundAuglagCostEntity::getStateMultiplier() const
{
    return _xlam;
}

VecConstRef IterativeLQR::BoundAuglagCostEntity::getInputMultiplier() const
{
    return _ulam;
}

void IterativeLQR::IntermediateCostEntity::setCost(casadi::Function _l,
                                                   casadi::Function _dl,
                                                   casadi::Function _ddl)
{
    l = _l;
    dl = _dl;
    ddl = _ddl;
}

Eigen::Ref<const Eigen::VectorXd>
IterativeLQR::IntermediateCostEntity::q() const
{
    return dl.getOutput(0).col(0);
}

Eigen::Ref<const Eigen::VectorXd>
IterativeLQR::IntermediateCostEntity::r() const
{
    return dl.getOutput(1).col(0);
}

double IterativeLQR::IntermediateCostEntity::evaluate(VecConstRef x,
                                                      VecConstRef u, int k)
{
    // compute cost value
    l.setInput(0, x);
    l.setInput(1, u);
    set_param_inputs(param, k, l);
    l.call();

    _cost_eval = l.getOutput(0).value();

    return _cost_eval;
}

void IterativeLQR::IntermediateCostEntity::quadratize(VecConstRef x,
                                                      VecConstRef u, int k,
                                                      Eigen::MatrixXd &Q,
                                                      Eigen::MatrixXd &R,
                                                      Eigen::MatrixXd &P)
{
#ifdef HORIZON_PROFILING
    horizon::utils::Timer tm(
        _timer_name.get("quadratize_", l.function().name(), "_inner"),
        on_timer_toc);
#endif

    // compute cost gradient
    dl.setInput(0, x);
    dl.setInput(1, u);
    set_param_inputs(param, k, dl);
    dl.call();

    // compute cost hessian
    ddl.setInput(0, x);
    ddl.setInput(1, u);
    set_param_inputs(param, k, ddl);

    std::array<Eigen::Ref<Eigen::MatrixXd>, 3> out = {Q, R, P};
    ddl.call_accumulate(out);
}

bool IterativeLQR::IntermediateCostEntity::quadratizeLocal(
    VecConstRef x, VecConstRef u, int k, const ilqr::StateSpace *,
    const ilqr::StageGeometry &, Eigen::MatrixXd &Q, Eigen::MatrixXd &R,
    Eigen::MatrixXd &P, Eigen::VectorXd &q, Eigen::VectorXd &r)
{
    if (!local.is_valid())
    {
        return false;
    }
    local.setInput(0, x);
    local.setInput(1, u);
    set_param_inputs(param, k, local);
    _localCost.setZero(1, 1);
    Eigen::Map<Eigen::MatrixXd> qm(q.data(), q.size(), 1),
        rm(r.data(), r.size(), 1);
    std::array<Eigen::Ref<Eigen::MatrixXd>, 6> out = {_localCost, qm, rm,
                                                      Q,          R,  P};
    local.call_accumulate(out);
    _cost_eval = _localCost(0, 0);
    return true;
}

// Reshape local derivatives {value, jac, hess} into sparse accumulation
// blocks {cost, q, r, Q, R, P}, so quadratization adds structural nonzeros
// only, as the Euclidean path does, instead of expanding dense Hessians.
casadi::Function IterativeLQR::IntermediateCostEntity::LocalBlocks(
    const casadi::Function &local, int nt, int nu, bool gauss_newton)
{
    using casadi::MX;
    using casadi::Slice;
    std::vector<MX> inputs;
    for (casadi_int i = 0; i < local.n_in(); ++i)
    {
        inputs.push_back(MX::sym(local.name_in(i), local.sparsity_in(i)));
    }
    const auto out = local(inputs);
    const auto &value = out.at(0), &jac = out.at(1), &hess = out.at(2);
    const auto Jx = jac(Slice(), Slice(0, nt)),
               Ju = jac(Slice(), Slice(nt, nt + nu));
    const auto cost = gauss_newton ? .5 * MX::sumsqr(value) : value;
    const auto q = gauss_newton ? MX::mtimes(Jx.T(), value) : MX(Jx.T());
    const auto r = gauss_newton ? MX::mtimes(Ju.T(), value) : MX(Ju.T());
    casadi::Function blocks(
        local.name() + "_blocks", inputs,
        {cost, q, r, hess(Slice(0, nt), Slice(0, nt)),
         hess(Slice(nt, nt + nu), Slice(nt, nt + nu)),
         hess(Slice(nt, nt + nu), Slice(0, nt))},
        local.name_in(), {"cost", "q", "r", "Q", "R", "P"});
    return local.is_a("SXFunction") ? blocks.expand() : blocks;
}

std::string IterativeLQR::IntermediateCostEntity::getName()
{
    return l.function().name();
}

casadi::Function
IterativeLQR::IntermediateCostEntity::Gradient(const casadi::Function &f)
{
    return f.factory(f.name() + "_grad", f.name_in(), {"grad:l:x", "grad:l:u"});
}

casadi::Function
IterativeLQR::IntermediateCostEntity::Hessian(const casadi::Function &df)
{
    return df.factory(df.name() + "_hess", df.name_in(),
                      {"jac:grad_l_x:x", "jac:grad_l_u:u", "jac:grad_l_u:x"});
}

void IterativeLQR::IntermediateResidualEntity::setResidual(
    casadi::Function _res, casadi::Function _dres)
{
    res = _res;
    dres = _dres;

    int nx = _res.size1_in(0);
    int nu = _res.size1_in(1);

    _q.setZero(nx);
    _r.setZero(nu);
}

double IterativeLQR::IntermediateResidualEntity::evaluate(VecConstRef x,
                                                          VecConstRef u, int k)
{
    res.setInput(0, x);
    res.setInput(1, u);
    set_param_inputs(param, k, res);
    res.call();

    _cost_eval = res.getOutput(0).squaredNorm();

    return _cost_eval;
}

void IterativeLQR::IntermediateResidualEntity::quadratize(VecConstRef x,
                                                          VecConstRef u, int k,
                                                          Eigen::MatrixXd &Q,
                                                          Eigen::MatrixXd &R,
                                                          Eigen::MatrixXd &P)
{
#ifdef HORIZON_PROFILING
    horizon::utils::Timer tm(
        _timer_name.get("quadratize_", res.function().name(), "_inner"),
        on_timer_toc);
#endif

    evaluate(x, u, k);

    // compute residual jacobian
    dres.setInput(0, x);
    dres.setInput(1, u);
    set_param_inputs(param, k, dres);
    dres.call();

    // dres -> Jx, Ju
    // q = 2*Jx'*res
    // r = 2*Ju'*res
    // Q = 2*Jx'*Jx
    // R = 2*Ju'*Ju
    // P = 2*Ju'*Jx

    // |r(x, u)|^2
    // Jx'*r

    const auto &Jx = dres.getOutput(0);
    const auto &Ju = dres.getOutput(1);
    const auto &r = res.getOutput(0);

    _q.noalias() = 2.0 * Jx.transpose() * r;
    _r.noalias() = 2.0 * Ju.transpose() * r;
    Q.noalias() += 2.0 * Jx.transpose() * Jx;
    R.noalias() += 2.0 * Ju.transpose() * Ju;
    P.noalias() += 2.0 * Ju.transpose() * Jx;
}

std::string IterativeLQR::IntermediateResidualEntity::getName()
{
    return res.function().name();
}

casadi::Function
IterativeLQR::IntermediateResidualEntity::Jacobian(const casadi::Function &f)
{
    return f.factory(f.name() + "_jac", f.name_in(),
                     {"jac:res:x", "jac:res:u"});
}

const Eigen::MatrixXd &IterativeLQR::IntermediateCost::Q() const
{
    return space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get())
        ? _Qlocal
        : _Q;
}

const Eigen::MatrixXd &IterativeLQR::IntermediateCost::R() const
{
    return _R;
}

const Eigen::MatrixXd &IterativeLQR::IntermediateCost::P() const
{
    return space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get())
        ? _Plocal
        : _P;
}

VecConstRef IterativeLQR::IntermediateCost::q() const
{
    if (space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get()))
    {
        return _qlocal;
    }
    return _q;
}

VecConstRef IterativeLQR::IntermediateCost::r() const
{
    return _r;
}

IterativeLQR::IntermediateCost::IntermediateCost(int /*nx*/, int nu)
{
    _R.setZero(nu, nu);
    _r.setZero(nu);
}

double IterativeLQR::IntermediateCost::evaluate(VecConstRef x, VecConstRef u,
                                                int k)
{
    TIC(evaluate_cost_inner);

    double cost = 0.0;

    for (auto &it : items)
    {
        cost += it->evaluate(x, u, k);
    }

    return cost;
}

void IterativeLQR::IntermediateCost::quadratize(VecConstRef x, VecConstRef u,
                                                int k)
{
    TIC(quadratize_inner)
    const int ns = x.size(), nu = u.size(),
              nt = space ? space->tangentSize() : ns;
    const bool manifold =
        space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get());
    _R.setZero(nu, nu);
    _r.setZero(nu);
    _Qlocal.setZero(nt, nt);
    _Plocal.setZero(nu, nt);
    _qlocal.setZero(nt);
    const ilqr::StageGeometry access = space
        ? ilqr::StageGeometry(*space, x, geometry.get())
        : ilqr::StageGeometry(Eigen::MatrixXd::Identity(ns, ns));
    bool ambient = false;
    for (auto &it : items)
    {
        if (it->quadratizeLocal(x, u, k, space.get(), access, _Qlocal, _R,
                                _Plocal, _qlocal, _r))
        {
            continue;
        }
        if (!ambient)
        {
            _Q.setZero(ns, ns);
            _P.setZero(nu, ns);
            _q.setZero(ns);
            _curvatureGradient.setZero(ns);
            ambient = true;
        }
        it->quadratize(x, u, k, _Q, _R, _P);
        _q += it->q();
        _r += it->r();
        if (!it->gaussNewton())
        {
            _curvatureGradient += it->q();
        }
    }
    _R *= scale;
    _r *= scale;
    if (manifold)
    {
        if (ambient)
        {
            _Rx = access.retraction();
            _product.noalias() = _Q * _Rx;
            _Qlocal.noalias() += _Rx.transpose() * _product;
            if (!_curvatureGradient.isZero(0))
            {
                _curvature.resize(nt, nt);
                space->retractionHessian(x, _curvatureGradient, _curvature);
                _Qlocal += _curvature;
            }
            _Plocal.noalias() += _P * _Rx;
            _qlocal.noalias() += _Rx.transpose() * _q;
        }
        _Qlocal *= scale;
        _Plocal *= scale;
        _qlocal *= scale;
    }
    else
    {
        if (ambient)
        {
            _Q += _Qlocal;
            _P += _Plocal;
            _q += _qlocal;
        }
        else
        {
            _Q = _Qlocal;
            _P = _Plocal;
            _q = _qlocal;
        }
        _Q *= scale;
        _P *= scale;
        _q *= scale;
    }
}

void IterativeLQR::IntermediateCost::clear()
{
    items.clear();
}

void IterativeLQR::IntermediateCost::addCost(CostEntityBase::Ptr cost)
{
    items.emplace_back(cost);
}

IterativeLQR::ValueFunction::ValueFunction(int nx)
{
    S.setZero(nx, nx);
    s.setZero(nx);
}

IterativeLQR::BackwardPassResult::BackwardPassResult(int nx, int nu)
{
    Lu.setZero(nu, nx);
    lu.setZero(nu);
}

IterativeLQR::ForwardPassResult::ForwardPassResult(int nx, int nu, int N)
    : hxx_reg(0), alpha(0), accepted(false)
{
    xtrj.setZero(nx, N + 1);
    utrj.setZero(nu, N);
    merit = 0.0;
    step_length = 0.0;
    constraint_values.setZero(N + 1);
    defect_values.setZero(nx, N);

    mu_b = 0;
}

void IterativeLQR::ForwardPassResult::print(int N) const
{
    printf(
        "%2.2d al=%.1e  reg=%.1e  rho=%.1e  m=%.3e  f=%.3e  df=%.3e  mu_f=%.1e "
        " mu_c=%.1e  mu_b=%.1e  du=%.3e  con=%.3e  bound=%.3e  gap=%.3e \n",
        iter, alpha, hxx_reg, rho, merit / N, cost / N, f_der / N, mu_f, mu_c,
        mu_b, step_length, constraint_violation / N, bound_violation,
        defect_norm / N);
}

IterativeLQR::ConstraintToGo::ConstraintToGo(int nx, int nu) : _dim(0)
{
    const int c_max = nx * 10; // todo: better estimate
    _C.setZero(c_max, nx);
    _h.setZero(c_max);
    _D.setZero(c_max, nu);
}

void IterativeLQR::ConstraintToGo::set(MatConstRef C, VecConstRef h)
{
    _dim = h.size();
    _C.topRows(_dim) = C;
    _h.head(_dim) = h;
    _D.array().topRows(_dim) = 0; // note! we assume no input dependence here!
}

void IterativeLQR::ConstraintToGo::add(MatConstRef C, MatConstRef D,
                                       VecConstRef h)
{
    const int constr_size = h.size();

    if (_dim + constr_size >= _h.size())
    {
        throw std::runtime_error(
            "maximum constraint-to-go dimension "
            "exceeded: try reducing the svd_threshold parameter");
    }

    _C.middleRows(_dim, constr_size) = C;
    _D.middleRows(_dim, constr_size) = D;
    _h.segment(_dim, constr_size) = h;
    _dim += constr_size;
}

void IterativeLQR::ConstraintToGo::add(MatConstRef C, VecConstRef h)
{
    const int constr_size = h.size();

    if (_dim + constr_size >= _h.size())
    {
        throw std::runtime_error(
            "maximum constraint-to-go dimension "
            "exceeded: try reducing the svd_threshold parameter");
    }

    _C.middleRows(_dim, constr_size) = C;
    _D.middleRows(_dim, constr_size).setZero();
    _h.segment(_dim, constr_size) = h;
    _dim += constr_size;
}

void IterativeLQR::ConstraintToGo::set(const IterativeLQR::Constraint &constr)
{
    if (!constr.is_valid())
    {
        clear();
        return;
    }

    _dim = constr.h().size();
    _C.topRows(_dim) = constr.C();
    _h.head(_dim) = constr.h();
    _D.array().topRows(_dim) = 0; // note! we assume no input dependence here!
}

void IterativeLQR::ConstraintToGo::propagate_backwards(
    MatConstRef A, MatConstRef B, VecConstRef d,
    const Eigen::SparseMatrix<double> *As, const Eigen::SparseMatrix<double> *Bs)
{
    // tbd: avoid allocations

    if (Bs)
    {
        _D.topRows(_dim) = Eigen::MatrixXd(C() * *Bs);
    }
    else
    {
        _D.topRows(_dim) = C() * B;
    }
    _h.head(_dim) = h() + C() * d; // note: check sign!
    // note: C must be modified last!
    if (As)
    {
        _C.topRows(_dim) = Eigen::MatrixXd(C() * *As);
    }
    else
    {
        _C.topRows(_dim) = C() * A;
    }
}

void IterativeLQR::ConstraintToGo::add(const Constraint &constr)
{
    if (!constr.is_valid())
    {
        return;
    }

    add(constr.C(), constr.D(), constr.h());
}

void IterativeLQR::ConstraintToGo::clear()
{
    _dim = 0;
}

void IterativeLQR::ConstraintToGo::copyTo(Eigen::MatrixXd &C,
                                          Eigen::MatrixXd &D,
                                          Eigen::VectorXd &h) const
{
    C = _C.topRows(_dim);
    D = _D.topRows(_dim);
    h = _h.head(_dim);
}

int IterativeLQR::ConstraintToGo::dim() const
{
    return _dim;
}

Eigen::Ref<const Eigen::MatrixXd> IterativeLQR::ConstraintToGo::C() const
{
    return _C.topRows(_dim);
}

MatConstRef IterativeLQR::ConstraintToGo::D() const
{
    return _D.topRows(_dim);
}

Eigen::Ref<const Eigen::VectorXd> IterativeLQR::ConstraintToGo::h() const
{
    return _h.head(_dim);
}

const Eigen::MatrixXd &IterativeLQR::ConstraintEntity::C() const
{
    if (native || local.is_valid())
    {
        return nativeC;
    }
    return df.getOutput(0);
}

const Eigen::MatrixXd &IterativeLQR::ConstraintEntity::D() const
{
    if (native || local.is_valid())
    {
        return nativeD;
    }
    return df.getOutput(1);
}

Eigen::Ref<const Eigen::VectorXd> IterativeLQR::ConstraintEntity::h() const
{
    return _hvalue;
}

bool IterativeLQR::ConstraintEntity::is_valid() const
{
    return bool(native) || f.is_valid();
}

IterativeLQR::ConstraintEntity::ConstraintEntity()
{
}

void IterativeLQR::ConstraintEntity::linearize(VecConstRef x, VecConstRef u,
                                               int k)
{
    if (native)
    {
        native->setInput(x, u, k, param);
        native->jac.resize(native->value.size(), native->z.size());
        native->function->valueAndJacobian(native->z, native->value,
                                           native->jac);
        const auto target = targets.find(k);
        _hvalue =
            native->value - (target == targets.end() ? _hdes : target->second);
        nativeC = native->jac.leftCols(x.size());
        nativeD = native->jac.middleCols(x.size(), u.size());
        return;
    }
    if (!is_valid())
    {
        return;
    }

#ifdef HORIZON_PROFILING
    horizon::utils::Timer tm(
        _timer_name.get("linearize_", f.function().name(), "_inner"),
        on_timer_toc);
#endif

    // compute constraint value
    evaluate(x, u, k);

    // compute constraint jacobian
    df.setInput(0, x);
    df.setInput(1, u);
    set_param_inputs(param, k, df);
    df.call();
}

void IterativeLQR::ConstraintEntity::evaluate(VecConstRef x, VecConstRef u,
                                              int k)
{
    if (!is_valid())
    {
        return;
    }

    const auto target = targets.find(k);
    const auto &desired = target == targets.end() ? _hdes : target->second;
    if (native)
    {
        native->setInput(x, u, k, param);
        native->function->evaluate(native->z, native->value);
        _hvalue = native->value - desired;
        return;
    }
    // compute constraint value
    f.setInput(0, x);
    f.setInput(1, u);
    set_param_inputs(param, k, f);
    f.call();

    // remove target value and save it
    _hvalue = f.getOutput(0).col(0) - desired;
}

void IterativeLQR::ConstraintEntity::setConstraint(casadi::Function h)
{
    f = h;
    df = Jacobian(h);
    _hdes.setZero(f.function().size1_out(0));
}

void IterativeLQR::ConstraintEntity::setConstraint(casadi::Function h,
                                                   casadi::Function dh)
{
    f = h;
    df = dh;
    _hdes.setZero(f.function().size1_out(0));
}

void IterativeLQR::ConstraintEntity::setTargetValue(const Eigen::VectorXd &hdes)
{
    const int size = native ? native->function->outputSize() : _hdes.size();
    if (hdes.size() != size || !hdes.allFinite())
    {
        throw std::invalid_argument("target value size mismatch");
    }

    _hdes = hdes;
}

casadi::Function
IterativeLQR::ConstraintEntity::Jacobian(const casadi::Function &h)
{
    return h.factory(h.name() + "_jac", h.name_in(), {"jac:h:x", "jac:h:u"});
}

const Eigen::MatrixXd &IterativeLQR::Constraint::C() const
{
    if (space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get()))
    {
        return _Clocal;
    }
    return _C;
}

const Eigen::MatrixXd &IterativeLQR::Constraint::D() const
{
    return _D;
}

VecConstRef IterativeLQR::Constraint::h() const
{
    return _h;
}

int IterativeLQR::Constraint::size() const
{
    return _h.size();
}

bool IterativeLQR::Constraint::is_valid() const
{
    return !items.empty();
}

IterativeLQR::Constraint::Constraint(int nx, int nu)
{
    _C.setZero(0, nx);
    _D.setZero(0, nu);
}

void IterativeLQR::Constraint::linearize(VecConstRef x, VecConstRef u, int k)
{
    TIC(linearize_constraint_inner);
    const bool manifold =
        space && !dynamic_cast<const ilqr::EuclideanSpace *>(space.get());
    const int nt = space ? space->tangentSize() : x.size();
    const ilqr::StageGeometry access = space
        ? ilqr::StageGeometry(*space, x, geometry.get())
        : ilqr::StageGeometry(Eigen::MatrixXd::Identity(x.size(), x.size()));
    _Clocal.resize(_h.size(), nt);
    int i = 0;
    for (auto &it : items)
    {
        const int nc = it->C().rows();
        if (it->native || it->local.is_valid())
        {
            it->linearizeLocal(x, u, k, space.get(), access);
            if (manifold)
            {
                _Clocal.middleRows(i, nc) = it->C();
            }
            else
            {
                _C.middleRows(i, nc) = it->C();
            }
        }
        else
        {
            if (manifold)
            {
                ilqr::CompatibilityDiagnostics::hit(
                    it.get(), ilqr::CompatibilityKind::LocalCompilation);
            }
            it->linearize(x, u, k);
            if (!manifold)
            {
                _C.middleRows(i, nc) = it->C();
            }
            if (manifold)
            {
                _Clocal.middleRows(i, nc).noalias() =
                    it->C() * access.retraction();
            }
        }
        _D.middleRows(i, nc) = it->D();
        _h.segment(i, nc) = it->h();
        i += nc;
    }
}

void IterativeLQR::Constraint::evaluate(VecConstRef x, VecConstRef u, int k)
{
    TIC(evaluate_constraint_inner)

    int i = 0;
    for (auto &it : items)
    {
        int nc = it->C().rows();
        it->evaluate(x, u, k);
        _h.segment(i, nc) = it->h();
        i += nc;

        //        std::cout << "constr[" << k << "]: " <<
        //        it->f.function().name() <<
        //                     "[" << nc << "] \n";
    }
}

void IterativeLQR::Constraint::addConstraint(ConstraintEntity::Ptr h)
{
    items.emplace_back(h);

    int total_size = size();
    total_size += h->C().rows();

    if (!space || dynamic_cast<const ilqr::EuclideanSpace *>(space.get()))
    {
        _C.setZero(total_size, _C.cols());
    }
    _D.setZero(total_size, _D.cols());
    _h.setZero(total_size);
}

void IterativeLQR::Constraint::clear()
{
    items.clear();
    _C.setZero(0, _C.cols());
    _D.setZero(0, _D.cols());
    _h.setZero(0);
}

IterativeLQR::ConstraintEntity::Ptr
IterativeLQR::ConstraintEntity::clone() const
{
    auto result = std::make_shared<ConstraintEntity>(*this);
    if (native)
    {
        result->native = std::make_shared<FunctionWorkspace>(*native);
    }
    return result;
}

IterativeLQR::~IterativeLQR()
{
    {
        std::lock_guard<std::mutex> lock(_th_work_avail_mtx);
        _th_exit = true;
    }
    _th_work_avail_cond.notify_all();
    for (auto &thread : _th_pool)
    {
        thread.join();
    }
}
