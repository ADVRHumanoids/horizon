#include "ilqr/qp_solver.h"

#include <stdexcept>

#include "ilqr_qp_backends.h"

namespace horizon::ilqr
{

std::vector<std::string> availableQpSolvers()
{
    std::vector<std::string> names;
#ifdef HORIZON_WITH_OSQP
    names.push_back("osqp");
#endif
#ifdef HORIZON_WITH_PROXQP
    names.push_back("proxqp");
#endif
#ifdef HORIZON_WITH_DAQP
    names.push_back("daqp");
#endif
    return names;
}

std::unique_ptr<QpSolver> makeQpSolver(const std::string &name, const QpSettings &settings)
{
#ifdef HORIZON_WITH_OSQP
    if (name == "osqp")
    {
        return qp::makeOsqp(settings);
    }
#endif
#ifdef HORIZON_WITH_PROXQP
    if (name == "proxqp")
    {
        return qp::makeProxqp(settings);
    }
#endif
#ifdef HORIZON_WITH_DAQP
    if (name == "daqp")
    {
        return qp::makeDaqp(settings);
    }
#endif
    throw std::invalid_argument("QP backend '" + name + "' is unknown or not compiled in (HORIZON_WITH_QP)");
}

} // namespace horizon::ilqr
