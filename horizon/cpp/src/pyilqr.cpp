#if defined(HORIZON_WITH_KOKKOS) && defined(HORIZON_WITH_PINOCCHIO)
#include "horizon/device_collision.h"
#endif
#include "pyilqr_helpers.h"
#include "ilqr/ocp_qp_solver.h"
#include "ilqr/options.h"

void bindIlqrFunctions(py::module_ &m);
void bindIlqrCollision(py::module_ &m);
void bindReference(py::module_ &m);
#ifdef HORIZON_WITH_PINOCCHIO
void bindIlqrPinocchio(py::module_ &m);
#endif

namespace
{
void bindOcpQp(py::module_ &m)
{
    using namespace horizon::ilqr;
    m.def("availableOcpQpSolvers", &availableOcpQpSolvers,
          "structured OCP-QP backends (ilqr.step_solver) compiled in");
    py::class_<OcpQpStage>(m, "OcpQpStage")
        .def(py::init<>())
        .def_readwrite("A", &OcpQpStage::A)
        .def_readwrite("B", &OcpQpStage::B)
        .def_readwrite("b", &OcpQpStage::b)
        .def_readwrite("Q", &OcpQpStage::Q)
        .def_readwrite("S", &OcpQpStage::S)
        .def_readwrite("R", &OcpQpStage::R)
        .def_readwrite("q", &OcpQpStage::q)
        .def_readwrite("r", &OcpQpStage::r)
        .def_readwrite("idxbx", &OcpQpStage::idxbx)
        .def_readwrite("idxbu", &OcpQpStage::idxbu)
        .def_readwrite("lbx", &OcpQpStage::lbx)
        .def_readwrite("ubx", &OcpQpStage::ubx)
        .def_readwrite("lbu", &OcpQpStage::lbu)
        .def_readwrite("ubu", &OcpQpStage::ubu)
        .def_readwrite("C", &OcpQpStage::C)
        .def_readwrite("D", &OcpQpStage::D)
        .def_readwrite("lg", &OcpQpStage::lg)
        .def_readwrite("ug", &OcpQpStage::ug)
        .def_readwrite("soft", &OcpQpStage::soft)
        .def_readwrite("Zl", &OcpQpStage::Zl)
        .def_readwrite("Zu", &OcpQpStage::Zu)
        .def_readwrite("zl", &OcpQpStage::zl)
        .def_readwrite("zu", &OcpQpStage::zu);
    py::class_<OcpQpSettings>(m, "OcpQpSettings")
        .def(py::init<>())
        .def_readwrite("mode", &OcpQpSettings::mode)
        .def_readwrite("tolerance", &OcpQpSettings::tolerance)
        .def_readwrite("max_iterations", &OcpQpSettings::max_iterations)
        .def_readwrite("regularization", &OcpQpSettings::regularization)
        .def_readwrite("warm_start", &OcpQpSettings::warm_start);
    py::class_<OcpQpResult>(m, "OcpQpResult")
        .def_readonly("solved", &OcpQpResult::solved)
        .def_readonly("status", &OcpQpResult::status)
        .def_readonly("message", &OcpQpResult::message)
        .def_readonly("iterations", &OcpQpResult::iterations)
        .def_readonly("max_residual", &OcpQpResult::max_residual)
        .def_readonly("x", &OcpQpResult::x)
        .def_readonly("u", &OcpQpResult::u)
        .def_readonly("pi", &OcpQpResult::pi)
        .def_readonly("y", &OcpQpResult::y)
        .def_readonly("yx", &OcpQpResult::yx)
        .def_readonly("yu", &OcpQpResult::yu)
        .def_readonly("sl", &OcpQpResult::sl)
        .def_readonly("su", &OcpQpResult::su);
    py::class_<OcpQpSolver>(m, "OcpQpSolver")
        .def(py::init(
                 [](const std::string &name, const OcpQpSettings &settings)
                 { return makeOcpQpSolver(name, settings); }),
             py::arg("name") = "hpipm", py::arg("settings") = OcpQpSettings{})
        .def_property_readonly("name", &OcpQpSolver::name)
        .def("reset", &OcpQpSolver::reset)
        .def(
            "solve",
            [](OcpQpSolver &self, const std::vector<OcpQpStage> &stages)
            {
                OcpQp qp{stages};
                py::gil_scoped_release release;
                return self.solve(qp);
            },
            py::arg("stages"));
}
} // namespace

PYBIND11_MODULE(pyilqr, m)
{
    m.def(
        "optionTable",
        []
        {
            py::list rows;
            for (const auto &o : horizon::ilqr::optionTable())
            {
                py::dict row;
                row["name"] = o.name;
                row["type"] = o.type;
                row["default"] = o.default_value;
                row["doc"] = o.doc;
                rows.append(row);
            }
            return rows;
        },
        "every iLQR option: name, type, default and meaning");
    m.def("checkOption", &horizon::ilqr::checkOption, py::arg("key"),
          "raise ValueError for an unknown iLQR option, naming the closest");
    m.def("availableQpSolvers", &horizon::ilqr::availableQpSolvers,
          "QP backends for ilqr.initial_state_qp compiled into this module");
    bindOcpQp(m);
    bindIlqrFunctions(m);
    bindReference(m);
    bindIlqrCollision(m);
#ifdef HORIZON_WITH_PINOCCHIO
    bindIlqrPinocchio(m);
#endif

    py::class_<IterativeLQR::ForwardPassResult>(m, "ForwardPassResult")
        .def("print", &IterativeLQR::ForwardPassResult::print, py::arg("N") = 1)
        .def_readonly("xtrj", &IterativeLQR::ForwardPassResult::xtrj)
        .def_readonly("utrj", &IterativeLQR::ForwardPassResult::utrj)
        .def_readonly("accepted", &IterativeLQR::ForwardPassResult::accepted)
        .def_readonly("rho", &IterativeLQR::ForwardPassResult::rho)
        .def_readonly("alpha", &IterativeLQR::ForwardPassResult::alpha)
        .def_readonly("hxx_reg", &IterativeLQR::ForwardPassResult::hxx_reg)
        .def_readonly("derivative_evaluations",
                      &IterativeLQR::ForwardPassResult::derivative_evaluations)
        .def_readonly("value_evaluations",
                      &IterativeLQR::ForwardPassResult::value_evaluations)
        .def_readonly("predicted_reduction",
                      &IterativeLQR::ForwardPassResult::predicted_reduction)
        .def_readonly("actual_reduction",
                      &IterativeLQR::ForwardPassResult::actual_reduction)
        .def_readonly("model_agreement",
                      &IterativeLQR::ForwardPassResult::model_agreement)
        .def_readonly("used_correction",
                      &IterativeLQR::ForwardPassResult::used_correction)
        .def_readonly("collision_alpha_max",
                      &IterativeLQR::ForwardPassResult::collision_alpha_max)
        .def_readonly("collision_node",
                      &IterativeLQR::ForwardPassResult::collision_node)
        .def_readonly("collision_query",
                      &IterativeLQR::ForwardPassResult::collision_query)
        .def_readonly("collision_cost",
                      &IterativeLQR::ForwardPassResult::collision_cost)
        .def_readonly("collision_rejections",
                      &IterativeLQR::ForwardPassResult::collision_rejections)
        .def_readonly("auglag_eta",
                      &IterativeLQR::ForwardPassResult::auglag_eta)
        .def_readonly("auglag_omega",
                      &IterativeLQR::ForwardPassResult::auglag_omega)
        .def_readonly("auglag_inner",
                      &IterativeLQR::ForwardPassResult::auglag_inner)
        .def_readonly("bound_violation",
                      &IterativeLQR::ForwardPassResult::bound_violation)
        .def_readonly("constraint_violation",
                      &IterativeLQR::ForwardPassResult::constraint_violation)
        .def_readonly("constraint_values",
                      &IterativeLQR::ForwardPassResult::constraint_values)
        .def_readonly("defect_values",
                      &IterativeLQR::ForwardPassResult::defect_values)
        .def_readonly("cost", &IterativeLQR::ForwardPassResult::cost)
        .def_readonly("defect_norm",
                      &IterativeLQR::ForwardPassResult::defect_norm)
        .def_readonly("merit", &IterativeLQR::ForwardPassResult::merit)
        //            .def_readonly("armijo_merit",
        //            &IterativeLQR::ForwardPassResult::armijo_merit)
        .def_readonly("merit_der", &IterativeLQR::ForwardPassResult::merit_der)
        .def_readonly("mu_f", &IterativeLQR::ForwardPassResult::mu_f)
        .def_readonly("mu_c", &IterativeLQR::ForwardPassResult::mu_c)
        .def_readonly("iter", &IterativeLQR::ForwardPassResult::iter)
        .def_readonly("step_length",
                      &IterativeLQR::ForwardPassResult::step_length);

    py::class_<utils::ProfilingInfo>(m, "ProfilingInfo")
        .def_readonly("timings", &utils::ProfilingInfo::timings);

    py::class_<IterativeLQR>(m, "IterativeLQR")
        .def(py::init(&construct), py::arg("fdyn"), py::arg("N"),
             py::arg("opt") = IterativeLQR::OptionDict{},
             py::arg("space") = nullptr)
        .def(py::init<const horizon::ilqr::FunctionManager &,
                      const std::string &, int, IterativeLQR::OptionDict,
                      std::shared_ptr<const horizon::ilqr::StateSpace>>(),
             py::arg("manager"), py::arg("dynamics"), py::arg("N"),
             py::arg("opt") = IterativeLQR::OptionDict{},
             py::arg("space") = nullptr)
#if defined(HORIZON_WITH_KOKKOS) && defined(HORIZON_WITH_PINOCCHIO)
        .def("setBatchedCost",
             [](IterativeLQR &solver, const std::vector<int> &nodes,
                const std::string &name,
                const horizon::collision::DeviceCollisionCost &cost,
                const std::vector<double> &node_scale)
             {
                 solver.setBatchedCost(nodes, name, cost, 0, node_scale);
             },
             py::arg("nodes"), py::arg("name"), py::arg("cost"),
             py::arg("node_scale") = std::vector<double>{})
        .def(
            "setBatchedInequality",
            [](IterativeLQR &solver, const std::vector<int> &nodes,
               const std::string &name,
               const horizon::collision::DeviceCollisionConstraint &batch,
               const Eigen::VectorXd &lb, const Eigen::VectorXd &ub,
               int offset)
            {
                solver.setBatchedInequality(nodes, name, batch, lb, ub,
                                            offset);
            },
            py::arg("nodes"), py::arg("name"), py::arg("batch"),
            py::arg("lb"), py::arg("ub"), py::arg("tangent_offset") = 0)
#endif
        .def("setCost",
             py::overload_cast<std::vector<int>,
                               const horizon::ilqr::FunctionManager &,
                               const std::string &>(&IterativeLQR::setCost))
        .def("setResidual",
             py::overload_cast<std::vector<int>,
                               const horizon::ilqr::FunctionManager &,
                               const std::string &>(&IterativeLQR::setResidual))
        .def("setConstraint",
             py::overload_cast<
                 std::vector<int>, const horizon::ilqr::FunctionManager &,
                 const std::string &, std::vector<Eigen::VectorXd>>(
                 &IterativeLQR::setConstraint),
             py::arg("indices"), py::arg("manager"), py::arg("name"),
             py::arg("targets") = std::vector<Eigen::VectorXd>{})
        .def("setIntermediateCost", set_inter_cost_wrapper_single)
        .def("setIntermediateResidual", set_residual_wrapper_single)
        .def("setIntermediateConstraint", set_inter_constraint_wrapper_single,
             py::arg("indices"), py::arg("h"), py::arg("target") = py::list())
        .def("setInequalityConstraint", set_inequality_constraint_wrapper,
             py::arg("indices"), py::arg("h"), py::arg("lb"), py::arg("ub"))
        .def("setInequalityConstraint",
             py::overload_cast<std::vector<int>, const horizon::ilqr::FunctionManager &,
                               const std::string &, const Eigen::VectorXd &,
                               const Eigen::VectorXd &>(
                 &IterativeLQR::setInequalityConstraint),
             py::arg("indices"), py::arg("manager"), py::arg("name"),
             py::arg("lb"), py::arg("ub"))
        .def("setInequalitySoftness", &IterativeLQR::setInequalitySoftness,
             py::arg("name"), py::arg("l1"), py::arg("l2") = 0.0)
        .def("getOcpQpInfo",
             [](const IterativeLQR &solver)
             {
                 const auto &info = solver.ocpQpInfo();
                 py::dict d;
                 d["backend"] = info.backend;
                 d["calls"] = info.calls;
                 d["failures"] = info.failures;
                 d["iterations"] = info.iterations;
                 d["max_iterations"] = info.max_iterations;
                 d["elastic"] = info.elastic;
                 d["seconds_allocate"] = info.seconds_allocate;
                 d["seconds_fill"] = info.seconds_fill;
                 d["seconds_ipm"] = info.seconds_ipm;
                 d["seconds_extract"] = info.seconds_extract;
                 d["allocations"] = info.allocations;
                 d["rows"] = info.rows;
                 d["active_rows"] = info.active_rows;
                 d["seconds"] = info.seconds;
                 d["last_status"] = info.last_status;
                 return d;
             })
        .def("setStateRegularization", &IterativeLQR::setStateRegularization,
             py::arg("value"))
        .def("getStateRegularization", &IterativeLQR::stateRegularization)
        .def("getInitialStateQpInfo",
             [](const IterativeLQR &solver)
             {
                 const auto &info = solver.initialStateQpInfo();
                 py::dict d;
                 d["backend"] = info.backend;
                 d["calls"] = info.calls;
                 d["failures"] = info.failures;
                 d["iterations"] = info.iterations;
                 d["rows"] = info.rows;
                 d["active_rows"] = info.active_rows;
                 d["seconds"] = info.seconds;
                 d["last_status"] = info.last_status;
                 return d;
             })
        .def("setFinalCost", set_final_cost_wrapper)
        .def("setFinalConstraint", set_final_constraint_wrapper)
        .def("setStateBounds", &IterativeLQR::setStateBounds)
        .def(
            "setInputBounds",
            py::overload_cast<const Eigen::MatrixXd &, const Eigen::MatrixXd &>(
                &IterativeLQR::setInputBounds))
        .def("setInputBounds",
             py::overload_cast<double, double>(&IterativeLQR::setInputBounds))
        .def("fixInitialState", &IterativeLQR::fixInitialState)
        .def("setParameterValue", &IterativeLQR::setParameterValue,
             py::arg("pname"), py::arg("value"),
             py::arg("indices") = std::vector<int>{})
        .def("setIndices",
             py::overload_cast<const std::string &, const std::vector<int> &>(
                 &IterativeLQR::setIndices))
        .def("updateIndices", &IterativeLQR::updateIndices)
        .def("solve", &IterativeLQR::solve)
        .def("state", &IterativeLQR::state)
        .def("input", &IterativeLQR::input)
        .def("gain", &IterativeLQR::gain)
        .def("getProfilingInfo", &IterativeLQR::getProfilingInfo)
        .def("getCompatibilitySummary",
             [](const IterativeLQR &solver)
             {
                 py::list result;
                 for (const auto &counter : solver.compatibilitySummary())
                 {
                     py::dict row;
                     row["identity"] =
                         reinterpret_cast<std::uintptr_t>(counter.identity);
                     row["kind"] = static_cast<int>(counter.kind);
                     row["count"] = counter.count;
                     row["reason"] = counter.reason;
                     result.append(std::move(row));
                 }
                 return result;
             })
        .def("getIterationHistory", &IterativeLQR::getIterationHistory)
        .def("solveStatus", &IterativeLQR::solveStatus,
             "why the last solve() returned")
        .def("setIterationCallback", &IterativeLQR::setIterationCallback)
        .def("getStateTrajectory", &IterativeLQR::getStateTrajectory)
        .def("getInputTrajectory", &IterativeLQR::getInputTrajectory)
        .def("getConstraintsValues", &IterativeLQR::getConstraintsValues)
        .def("getIterationResult", &IterativeLQR::getIterationResult,
             py::return_value_policy::reference_internal)
        .def("getCostsValues", &IterativeLQR::getCostsValues)
        .def("setInitialState", &IterativeLQR::setInitialState)
        .def("setInputInitialGuess", &IterativeLQR::setInputInitialGuess)
        .def("setStateInitialGuess", &IterativeLQR::setStateInitialGuess);
}
