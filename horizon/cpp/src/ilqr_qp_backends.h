#pragma once

#include "ilqr/qp_solver.h"

// One translation unit per backend: their headers define clashing macros
// (DAQP's LOWER, for one) and must not meet.
namespace horizon::ilqr::qp
{
std::unique_ptr<QpSolver> makeOsqp(const QpSettings &);
std::unique_ptr<QpSolver> makeDaqp(const QpSettings &);
std::unique_ptr<QpSolver> makeProxqp(const QpSettings &);
} // namespace horizon::ilqr::qp
