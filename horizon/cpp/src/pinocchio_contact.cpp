#include "pinocchio_robot_internal.h"
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <cmath>
#include <set>

namespace horizon::kinematics
{
namespace
{
int contactSize(const std::vector<ContactSpec> &contacts)
{
    int result = 0;
    std::set<std::string> names;
    for (const auto &contact : contacts)
    {
        if (contact.dimension != 3 && contact.dimension != 6)
        {
            throw std::invalid_argument("contact dimension must be 3 or 6");
        }
        if (!names.insert(contact.frame).second)
        {
            throw std::invalid_argument("duplicate contact frame: " +
                                        contact.frame);
        }
        result += contact.dimension;
    }
    return result;
}
int torqueSize(const std::shared_ptr<const pinocchio::Model> &model,
               const ilqr::Matrix &actuation)
{
    if (!model)
    {
        throw std::invalid_argument("null Pinocchio model");
    }
    if (actuation.rows() == 0 && actuation.cols() == 0)
    {
        return model->nv;
    }
    if (actuation.rows() != model->nv || !actuation.allFinite())
    {
        throw std::invalid_argument(
            "actuation must be a finite nv by ntau matrix");
    }
    return actuation.cols();
}
std::shared_ptr<const ilqr::StateSpace>
contactInput(const std::shared_ptr<const pinocchio::Model> &model,
             const std::shared_ptr<const PinocchioConfiguration> &space,
             const std::vector<ContactSpec> &contacts,
             const ilqr::Matrix &actuation, bool inverse,
             const ContactDynamicsOptions &options)
{
    const int ntau = torqueSize(model, actuation);
    if (inverse && (options.activation || options.velocity_gain != 0.))
    {
        throw std::invalid_argument(
            "contact activation and velocity stabilization are forward-only");
    }
    if (!std::isfinite(options.velocity_gain) || options.velocity_gain < 0.)
    {
        throw std::invalid_argument(
            "contact velocity gain must be finite and nonnegative");
    }
    const int activations =
        options.activation ? static_cast<int>(contacts.size()) : 0;
    return detail::product(model, space,
                           inverse ? 2 * model->nv + contactSize(contacts)
                                   : model->nv + ntau + activations);
}
int contactOutput(const std::shared_ptr<const pinocchio::Model> &model,
                  const std::vector<ContactSpec> &contacts, bool inverse)
{
    if (!model)
    {
        throw std::invalid_argument("null Pinocchio model");
    }
    return model->nv + (inverse ? 0 : contactSize(contacts));
}

} // namespace
struct PinocchioContactDynamics::Impl : detail::PinocchioRobotImplBase
{
    std::vector<ContactSpec> contacts;
    std::vector<pinocchio::FrameIndex> frames;
    ContactDynamicsOptions options;
    ilqr::Matrix actuation, J, K;
    // gamma: classical contact acceleration at vdot = 0. contact_velocity:
    // J v. active: the activation of each contact row (ones without
    // activation inputs).
    ilqr::Vector gamma, contact_velocity, active, solution;
    // The KKT matrix [M, -J^T D; D J, I - D] is factored through the
    // Cholesky factors of M and of its contact Schur complement
    // S = D J M^-1 J^T D + I - D, SPD for activations in [0, 1]. A full
    // pivoting LU of K is the fallback when either factor is unreliable.
    Eigen::LLT<ilqr::Matrix> mass_factor, schur_factor;
    ilqr::Matrix minv_jt_d, schur, M;
    ilqr::Vector h;
    Eigen::FullPivLU<ilqr::Matrix> factor;
    bool structured = false;
    // Inverse-mode workspaces, reused across calls.
    PinocchioModelWorkspace::ForceVector fext;
    std::vector<Eigen::Matrix3d> rotations;
    ilqr::Matrix frame_jacobian;
    Eigen::Matrix<double, 3, Eigen::Dynamic> skew_jacobian;
    bool inverse;
    int nc;
    Impl(std::shared_ptr<const pinocchio::Model> model,
         std::shared_ptr<const PinocchioConfiguration> space,
         std::vector<ContactSpec> contacts, ilqr::Matrix actuation,
         bool inverse, std::shared_ptr<PinocchioModelWorkspace> workspace,
         ContactDynamicsOptions options)
        : PinocchioRobotImplBase(std::move(model), std::move(space),
                                 std::move(workspace)),
          contacts(std::move(contacts)), options(options),
          actuation(std::move(actuation)), inverse(inverse),
          nc(contactSize(this->contacts))
    {
        if (this->actuation.rows() == 0 && this->actuation.cols() == 0)
        {
            this->actuation =
                ilqr::Matrix::Identity(this->model.nv, this->model.nv);
        }
        if (inverse &&
            (this->actuation.rows() != this->actuation.cols() ||
             !this->actuation.isIdentity()))
        {
            throw std::invalid_argument(
                "inverse contact dynamics returns generalized torques; "
                "actuation is forward-only");
        }
        for (const auto &contact : this->contacts)
        {
            frames.push_back(detail::frameId(this->model, contact.frame));
        }
        fext.assign(this->model.njoints, pinocchio::Force::Zero());
        rotations.resize(this->contacts.size());
        frame_jacobian.setZero(6, this->model.nv);
        J.resize(nc, this->model.nv);
        gamma.resize(nc);
        contact_velocity.resize(nc);
        active.setOnes(nc);
        K.resize(this->model.nv + nc, this->model.nv + nc);
        solution.resize(K.rows());
    }
    void constraints(ilqr::Input v)
    {
        pinocchio::forwardKinematics(model, data(), q, v, zero);
        pinocchio::computeJointJacobians(model, data());
        pinocchio::updateFramePlacements(model, data());
        int offset = 0;
        for (std::size_t i = 0; i < contacts.size(); ++i)
        {
            ilqr::Matrix frame_jac = ilqr::Matrix::Zero(6, model.nv);
            pinocchio::getFrameJacobian(model, data(), frames[i],
                                        pinocchio::LOCAL_WORLD_ALIGNED,
                                        frame_jac);
            const auto acceleration =
                pinocchio::getFrameClassicalAcceleration(
                    model, data(), frames[i], pinocchio::LOCAL_WORLD_ALIGNED)
                    .toVector()
                    .eval();
            const int n = contacts[i].dimension;
            J.middleRows(offset, n) = frame_jac.topRows(n);
            gamma.segment(offset, n) = acceleration.head(n);
            offset += n;
        }
        contact_velocity.noalias() = J * v;
    }
    int torques() const
    {
        return actuation.cols();
    }
    // Expand one activation per contact to its rows.
    void activate(ilqr::Input z)
    {
        if (!options.activation)
        {
            return;
        }
        const auto m = z.tail(contacts.size());
        int offset = 0;
        for (std::size_t i = 0; i < contacts.size(); ++i)
        {
            active.segment(offset, contacts[i].dimension).setConstant(m[i]);
            offset += contacts[i].dimension;
        }
    }
    // Contact forces (world-aligned, at the contact frames) as joint-local
    // external forces, so that rnea(q, v, a, fext) = rnea(q, v, a) - J^T f.
    void externalForces(ilqr::Input force)
    {
        workspace->ensureFramePlacements(q);
        for (auto &f : fext)
        {
            f.setZero();
        }
        int offset = 0;
        for (std::size_t i = 0; i < contacts.size(); ++i)
        {
            const auto &frame = model.frames[frames[i]];
            rotations[i] = data().oMf[frames[i]].rotation();
            const Eigen::Vector3d linear =
                rotations[i].transpose() * force.segment<3>(offset);
            const Eigen::Vector3d angular = contacts[i].dimension == 6
                ? Eigen::Vector3d(rotations[i].transpose() *
                                  force.segment<3>(offset + 3))
                : Eigen::Vector3d::Zero();
            fext[frame.parent] +=
                frame.placement.act(pinocchio::Force(linear, angular));
            offset += contacts[i].dimension;
        }
    }
    // One RNEA-derivatives pass gives the value, dtau/d(q, v), M and the
    // joint Jacobians; the contact terms are read from the cached kinematics.
    void inverseLinearization(ilqr::Input z, ilqr::VectorOutput *value,
                              ilqr::MatrixOutput jac)
    {
        const int nv = model.nv;
        const auto v = z.segment(model.nq, nv), a = z.segment(model.nq + nv, nv),
                   force = z.tail(nc);
        externalForces(force);
        workspace->inverseDynamicsDerivatives(q, v, a, fext);
        auto &d = data();
        if (value)
        {
            *value = d.tau;
        }
        detail::symmetric(d.M);
        jac.leftCols(nv) = d.dtau_dq;
        jac.middleCols(nv, nv) = d.dtau_dv;
        jac.middleCols(2 * nv, nv) = d.M;
        int offset = 0;
        for (std::size_t i = 0; i < contacts.size(); ++i)
        {
            const int n = contacts[i].dimension;
            frame_jacobian.setZero();
            pinocchio::getFrameJacobian(model, d, frames[i], pinocchio::LOCAL,
                                        frame_jacobian);
            const auto &R = rotations[i];
            const Eigen::Vector3d linear =
                R.transpose() * force.segment<3>(offset);
            // d(J^T f)/dq for a force fixed in the world-aligned frame.
            Eigen::Matrix3d torque_skew = pinocchio::skew(linear);
            skew_jacobian.noalias() = torque_skew * frame_jacobian.bottomRows<3>();
            jac.leftCols(nv).noalias() -=
                frame_jacobian.topRows<3>().transpose() * skew_jacobian;
            if (n == 6)
            {
                const Eigen::Vector3d angular =
                    R.transpose() * force.segment<3>(offset + 3);
                torque_skew = pinocchio::skew(angular);
                skew_jacobian.noalias() =
                    torque_skew * frame_jacobian.bottomRows<3>();
                jac.leftCols(nv).noalias() -=
                    frame_jacobian.bottomRows<3>().transpose() * skew_jacobian;
            }
            // -J^T in LOCAL_WORLD_ALIGNED: rotate the local rows.
            jac.block(0, 3 * nv + offset, nv, 3).noalias() =
                -frame_jacobian.topRows<3>().transpose() * R.transpose();
            if (n == 6)
            {
                jac.block(0, 3 * nv + offset + 3, nv, 3).noalias() =
                    -frame_jacobian.bottomRows<3>().transpose() * R.transpose();
            }
            offset += n;
        }
    }
    static bool reliable(const Eigen::LLT<ilqr::Matrix> &llt)
    {
        if (llt.info() != Eigen::Success)
        {
            return false;
        }
        const auto d = llt.matrixLLT().diagonal();
        if (d.size() == 0)
        {
            return true;
        }
        const double lo = d.minCoeff(), hi = d.maxCoeff();
        // Squared pivots, as the 1e-12 LU threshold applies to K itself.
        return std::isfinite(hi) && lo > 0. && lo * lo > 1e-12 * hi * hi;
    }
    bool factorStructured()
    {
        mass_factor.compute(M);
        if (!reliable(mass_factor))
        {
            return false;
        }
        minv_jt_d = J.transpose() * active.asDiagonal();
        mass_factor.solveInPlace(minv_jt_d);
        schur.noalias() = active.asDiagonal() * J * minv_jt_d;
        schur.diagonal() += ilqr::Vector::Ones(nc) - active;
        schur_factor.compute(schur);
        return reliable(schur_factor);
    }
    // Solve K X = R, R = [R1; R2]: S Y = R2 - D J M^-1 R1,
    // X = M^-1 R1 + M^-1 J^T D Y.
    template <typename Rhs>
    ilqr::Matrix kktSolve(const Rhs &rhs) const
    {
        if (!structured)
        {
            return factor.solve(rhs);
        }
        const int nv = model.nv;
        ilqr::Matrix result(rhs.rows(), rhs.cols());
        auto x = result.topRows(nv);
        auto y = result.bottomRows(nc);
        x = mass_factor.solve(rhs.topRows(nv));
        y = rhs.bottomRows(nc);
        y.noalias() -= active.asDiagonal() * (J * x);
        schur_factor.solveInPlace(y);
        x.noalias() += minv_jt_d * y;
        return result;
    }
    void solve(ilqr::Input z)
    {
        const auto v = z.segment(model.nq, model.nv),
                   tau = z.segment(model.nq + model.nv, torques());
        activate(z);
        constraints(v);
        M = pinocchio::crba(model, data(), q);
        detail::symmetric(M);
        h = pinocchio::nonLinearEffects(model, data(), q, v);
        K.setZero();
        K.topLeftCorner(model.nv, model.nv) = M;
        K.topRightCorner(model.nv, nc) = -J.transpose() * active.asDiagonal();
        K.bottomLeftCorner(nc, model.nv) = active.asDiagonal() * J;
        K.bottomRightCorner(nc, nc).diagonal() =
            ilqr::Vector::Ones(nc) - active;
        ++counters.contact_kkt_factorizations;
        structured = factorStructured();
        if (!structured)
        {
            factor.compute(K);
            factor.setThreshold(1e-12);
            if (!factor.isInvertible())
            {
                throw ilqr::EvaluationError(
                    "singular contact dynamics: contact rows must be "
                    "independent and mass matrix invertible");
            }
        }
        ilqr::Vector rhs(K.rows());
        rhs.head(model.nv) = actuation * tau - h;
        rhs.tail(nc) = -active.cwiseProduct(
            gamma + options.velocity_gain * contact_velocity);
        solution = kktSolve(rhs);
        const auto failed = [&] {
            return !solution.allFinite() ||
                (K * solution - rhs).norm() > 1e-8 * (1 + rhs.norm());
        };
        if (structured && failed())
        {
            structured = false;
            factor.compute(K);
            factor.setThreshold(1e-12);
            if (!factor.isInvertible())
            {
                throw ilqr::EvaluationError(
                    "singular contact dynamics: contact rows must be "
                    "independent and mass matrix invertible");
            }
            solution = factor.solve(rhs);
        }
        if (failed())
        {
            throw ilqr::EvaluationError("contact dynamics KKT solve failed");
        }
    }
};
PinocchioContactDynamics::PinocchioContactDynamics(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const PinocchioConfiguration> space,
    std::vector<ContactSpec> contacts, ilqr::Matrix actuation, bool inverse,
    std::shared_ptr<PinocchioModelWorkspace> workspace,
    ContactDynamicsOptions options)
    : TangentFunction(
          contactInput(model, space, contacts, actuation, inverse, options),
          contactOutput(model, contacts, inverse)),
      _impl(std::make_unique<Impl>(std::move(model), std::move(space),
                                   std::move(contacts), std::move(actuation),
                                   inverse, std::move(workspace), options))
{
}
PinocchioContactDynamics::~PinocchioContactDynamics() = default;
std::unique_ptr<ilqr::Function> PinocchioContactDynamics::clone() const
{
    return std::make_unique<PinocchioContactDynamics>(
        _impl->source, _impl->space, _impl->contacts, _impl->actuation,
        _impl->inverse, _impl->workspace_prototype, _impl->options);
}
void PinocchioContactDynamics::setEvaluationContext(
    const std::shared_ptr<ilqr::EvaluationContext> &context)
{
    _impl->setEvaluationContext(context);
}
const NativeDynamicsCounters &PinocchioContactDynamics::dynamicsCounters() const
{
    return _impl->counters;
}
void PinocchioContactDynamics::evaluateImpl(ilqr::Input z,
                                            ilqr::VectorOutput out)
{
    auto &w = *_impl;
    w.prepare(z);
    const auto v = z.segment(w.model.nq, w.model.nv);
    if (w.inverse)
    {
        w.externalForces(z.tail(w.nc));
        w.workspace->inverseDynamics(
            w.q, v, z.segment(w.model.nq + w.model.nv, w.model.nv), w.fext);
        out = w.data().tau;
    }
    else
    {
        w.workspace->invalidate();
        w.solve(z);
        out = w.solution;
    }
}
void PinocchioContactDynamics::tangentJacobian(ilqr::Input z,
                                               ilqr::MatrixOutput jac)
{
    auto &w = *_impl;
    w.prepare(z);
    if (w.inverse)
    {
        w.inverseLinearization(z, nullptr, jac);
        return;
    }
    w.workspace->invalidate();
    w.solve(z);
    linearizeFromNominal(z, jac);
}
void PinocchioContactDynamics::valueAndTangentJacobian(ilqr::Input z,
                                                       ilqr::VectorOutput value,
                                                       ilqr::MatrixOutput jac)
{
    if (_impl->inverse)
    {
        _impl->prepare(z);
        _impl->inverseLinearization(z, &value, jac);
        return;
    }
    // evaluateImpl prepares and factors exactly one nominal system. The
    // derivative below reuses its solution and factorization within this call.
    evaluateImpl(z, value);
    linearizeFromNominal(z, jac);
}
void PinocchioContactDynamics::linearizeFromNominal(ilqr::Input z,
                                                    ilqr::MatrixOutput jac)
{
    // Forward (KKT) mode only; inverse mode uses Impl::inverseLinearization.
    auto &w = *_impl;
    const int nv = w.model.nv;
    const ilqr::Vector v = z.segment(w.model.nq, nv);
    const ilqr::Vector a = w.solution.head(nv), force = w.solution.tail(w.nc);
    pinocchio::container::aligned_vector<pinocchio::Force> external_forces(
        w.model.njoints, pinocchio::Force::Zero());
    ilqr::Matrix correction = ilqr::Matrix::Zero(nv, nv);
    pinocchio::computeJointJacobians(w.model, w.data(), w.q);
    pinocchio::updateFramePlacements(w.model, w.data());
    int force_offset = 0;
    for (std::size_t index = 0; index < w.contacts.size(); ++index)
    {
        const auto frame = w.frames[index];
        const auto &placement = w.model.frames[frame];
        const auto &rotation = w.data().oMf[frame].rotation();
        // The generalized force is J^T D f.
        const double m = w.active[force_offset];
        const Eigen::Vector3d local_force =
            m * rotation.transpose() * force.segment<3>(force_offset);
        Eigen::Vector3d local_torque = Eigen::Vector3d::Zero();
        if (w.contacts[index].dimension == 6)
        {
            local_torque =
                m * rotation.transpose() * force.segment<3>(force_offset + 3);
        }
        external_forces[placement.parent] += placement.placement.act(
            pinocchio::Force(local_force, local_torque));
        ilqr::Matrix frame_jacobian = ilqr::Matrix::Zero(6, nv);
        pinocchio::getFrameJacobian(w.model, w.data(), frame, pinocchio::LOCAL,
                                    frame_jacobian);
        correction.noalias() -= frame_jacobian.topRows(3).transpose() *
            pinocchio::skew(local_force) * frame_jacobian.bottomRows(3);
        correction.noalias() -= frame_jacobian.bottomRows(3).transpose() *
            pinocchio::skew(local_torque) * frame_jacobian.bottomRows(3);
        force_offset += w.contacts[index].dimension;
    }
    w.data().dtau_dq.setZero();
    w.data().dtau_dv.setZero();
    w.data().M.setZero();
    pinocchio::computeRNEADerivatives(w.model, w.data(), w.q, v, a,
                                      external_forces);
    ilqr::Matrix torque_q = w.data().dtau_dq, torque_v = w.data().dtau_dv,
                 M = w.data().M;
    detail::symmetric(M);
    torque_q += correction;
    jac.setZero();
    const int ntau = w.torques(),
              nm = w.options.activation ? static_cast<int>(w.contacts.size())
                                        : 0;
    const double kv = w.options.velocity_gain;
    ilqr::Matrix rhs = ilqr::Matrix::Zero(nv + w.nc, 2 * nv + ntau + nm);
    rhs.topLeftCorner(nv, nv) = -torque_q;
    rhs.block(0, nv, nv, nv) = -torque_v;
    rhs.block(0, 2 * nv, nv, ntau) = w.actuation;
    pinocchio::computeForwardKinematicsDerivatives(w.model, w.data(), w.q, v,
                                                   a);
    pinocchio::updateFramePlacements(w.model, w.data());
    int offset = 0;
    ilqr::Matrix dq, dv, da, velocity_q, velocity_v;
    for (std::size_t i = 0; i < w.contacts.size(); ++i)
    {
        const int n = w.contacts[i].dimension;
        const double m = w.active[offset];
        if (kv != 0. && m != 0.)
        {
            detail::frameVelocityDerivatives(w.model, w.data(), w.frames[i],
                                             pinocchio::LOCAL_WORLD_ALIGNED,
                                             velocity_q, velocity_v);
        }
        if (m != 0.)
        {
            detail::classicalDerivatives(w.model, w.data(), w.frames[i],
                                         pinocchio::LOCAL_WORLD_ALIGNED, dq, dv,
                                         da, true);
            if (kv != 0.)
            {
                dq += kv * velocity_q;
                dv += kv * velocity_v;
            }
            rhs.block(nv + offset, 0, n, nv) = -m * dq.topRows(n);
            rhs.block(nv + offset, nv, n, nv) = -m * dv.topRows(n);
        }
        if (nm)
        {
            // Minus the derivative of the KKT residual with respect to m_i.
            const auto f = force.segment(offset, n);
            auto column = rhs.col(2 * nv + ntau + i);
            column.head(nv).noalias() = w.J.middleRows(offset, n).transpose() * f;
            column.segment(nv + offset, n) =
                f - w.J.middleRows(offset, n) * a -
                w.gamma.segment(offset, n) -
                kv * w.contact_velocity.segment(offset, n);
        }
        offset += n;
    }
    jac = w.kktSolve(rhs);
}
} // namespace horizon::kinematics
