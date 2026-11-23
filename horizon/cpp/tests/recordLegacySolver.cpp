// Standalone deterministic trace for comparing two builds of the same legacy
// solver. Numerical data is separate from wall-time benchmark measurements.
#include "horizon/pinocchio_kinematics.h"
#include "ilqr/casadi_function.h"
#include "ilqr/ilqr_impl.h"
#include <fstream>
#include <iomanip>
#include <pinocchio/algorithm/joint-configuration.hpp>

// Optional LD_PRELOAD allocator snapshots; absent during wall-time runs.
extern "C" void horizon_allocation_snapshot(const char *) __attribute__((weak));
using namespace horizon::ilqr;
namespace horizon
{
struct IterativeLQRTestAccess
{
    template <class Derived>
    static void write(std::ostream &out,
                      const Eigen::MatrixBase<Derived> &value)
    {
        out << value.rows() << ' ' << value.cols() << ' ';
        for (int j = 0; j < value.cols(); ++j)
        {
            for (int i = 0; i < value.rows(); ++i)
            {
                out << value(i, j) << ' ';
            }
        }
        out << '\n';
    }
    static void trace(IterativeLQR &solver, std::ostream &out)
    {
        const auto &result = solver.getIterationResult();
        out << result.iter << ' ' << result.accepted << ' ' << result.alpha
            << ' ' << result.cost << ' ' << result.constraint_violation << ' '
            << result.defect_norm << '\n';
        write(out, solver._xtrj);
        write(out, solver._utrj);
        for (const auto &step : solver._bp_res)
        {
            write(out, step.Lu);
            write(out, step.lu);
            write(out, step.glam);
            write(out, step.dx_lam);
        }
        for (const auto &dynamics : solver._dyn)
        {
            write(out, dynamics.A());
            write(out, dynamics.B());
            write(out, dynamics.d);
        }
    }
};
} // namespace horizon
int main(int argc, char **argv)
{
    if (argc != 2)
    {
        return 2;
    }
    std::ofstream out(argv[1]);
    out << std::setprecision(17);
    auto model = std::make_shared<pinocchio::Model>();
    auto base = model->addJoint(0, pinocchio::JointModelFreeFlyer(),
                                pinocchio::SE3::Identity(), "base");
    model->addJoint(base, pinocchio::JointModelRY(), pinocchio::SE3::Identity(),
                    "arm");
    auto space =
        std::make_shared<horizon::kinematics::PinocchioConfiguration>(model);
    SymbolicFunctionManager manager;
    manager.add(
        "dynamics",
        std::make_shared<horizon::kinematics::PinocchioStep>(space, .2));
    auto x = casadi::MX::sym("x", model->nq),
         u = casadi::MX::sym("u", model->nv);
    manager.addResidual("effort", {x, u}, u);
    for (int threads : {0, 2})
    {
        for (int kkt : {0, 1})
        {
            out << threads << ' ' << kkt << '\n';
            horizon::IterativeLQR solver(
                manager, "dynamics", 8,
                {{"ilqr.globalization", std::string("legacy")},
                 {"ilqr.compatibility_diagnostics", std::string("off")},
                 {"ilqr.codegen_enabled", 0},
                 {"ilqr.n_threads", threads},
                 {"ilqr.use_kkt_solver", kkt},
                 {"ilqr.merit_der_threshold", 1e-10}},
                space);
            solver.setResidual(horizon::Nodes::running(), manager, "effort");
            Vector start(model->nq), goal(model->nq),
                delta = Vector::LinSpaced(model->nv, -.2, .3);
            space->neutral(start);
            space->integrate(start, delta, goal);
            Matrix lower = Matrix::Constant(
                model->nq, 9, -std::numeric_limits<double>::infinity());
            Matrix upper = -lower;
            lower.col(0) = upper.col(0) = start;
            lower.col(8) = upper.col(8) = goal;
            solver.setStateBounds(lower, upper);
            Matrix guess(model->nq, 9);
            for (int k = 0; k <= 8; ++k)
            {
                Vector perturbation = (double(k) / 8) * delta;
                perturbation.array() += .04 * std::sin(k);
                space->integrate(start, perturbation, guess.col(k));
            }
            solver.setStateInitialGuess(guess);
            solver.setInputInitialGuess(Matrix::Constant(model->nv, 8, .01));
            solver.setIterationCallback(
                [&](const auto &)
                {
                    horizon::IterativeLQRTestAccess::trace(solver, out);
                    return true;
                });
            if (horizon_allocation_snapshot)
            {
                horizon_allocation_snapshot("workspace_ready");
            }
            out << "converged " << solver.solve(40) << '\n';
            if (horizon_allocation_snapshot)
            {
                horizon_allocation_snapshot("workspace_after_solve");
            }
            horizon::IterativeLQRTestAccess::trace(solver, out);
        }
    }
    return out.good() ? 0 : 3;
}
