#include "horizon/pinocchio_kinematics.h"
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <cmath>
#include <cstring>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/spatial/explog.hpp>
#include <pinocchio/spatial/skew.hpp>
#include <stdexcept>

namespace horizon::kinematics
{
namespace
{
std::shared_ptr<const pinocchio::Model>
checkedModel(std::shared_ptr<const pinocchio::Model> model)
{
    if (!model)
    {
        throw std::invalid_argument("null Pinocchio model");
    }
    return model;
}
std::shared_ptr<const ilqr::StateSpace>
checkedSpace(std::shared_ptr<const ilqr::StateSpace> space,
             const std::shared_ptr<const pinocchio::Model> &model)
{
    if (!space || space->stateSize() != model->nq ||
        space->tangentSize() != model->nv)
    {
        throw std::invalid_argument(
            "Pinocchio model and state-space dimensions differ");
    }
    return space;
}
// Exact frame Hessians need every joint to integrate by a local exponential
// or additively (revolute, prismatic, free-flyer, spherical, translation).
bool exactHessianJoints(const pinocchio::Model &model)
{
    for (std::size_t i = 1; i < model.joints.size(); ++i)
    {
        const std::string name = model.joints[i].shortname();
        const bool supported = name.rfind("JointModelR", 0) == 0 ||
            name.rfind("JointModelP", 0) == 0 || name == "JointModelFreeFlyer" ||
            name == "JointModelSpherical" || name == "JointModelTranslation";
        // JointModelPlanar shares the "JointModelP" prefix
        if (!supported || name == "JointModelPlanar")
        {
            return false;
        }
    }
    return true;
}

// hess += sum weight . d2 p / d delta2 for the origin p of frame, with
// q (+) delta = integrate(q, delta), from the WORLD joint Jacobians. For
// world joint Jacobian columns (v_a, w_a) supporting p, with point columns
// Jp_a = v_a + w_a x p, and a an ancestor of b:
//   d2p / d delta_a d delta_b = w_a x Jp_b.
// Within one joint the local exponential gives the symmetric part
//   (w_a x Jp_b + w_b x Jp_a) / 2.
void addPointHessian(const pinocchio::Model &model, const pinocchio::Data &data,
                     pinocchio::FrameIndex frame, const Eigen::Vector3d &weight,
                     std::vector<Eigen::Vector3d> &omega,
                     std::vector<Eigen::Vector3d> &point_jacobian,
                     ilqr::MatrixOutput hess)
{
    const auto joint = model.frames[frame].parent;
    if (weight.isZero(0) || joint == 0)
    {
        return;
    }
    const auto &rows = data.supports_fromRow[model.joints[joint].idx_v() +
                                             model.joints[joint].nv() - 1];
    const auto &p = data.oMf[frame].translation();
    const int n = rows.size();
    omega.resize(n);
    point_jacobian.resize(n);
    for (int a = 0; a < n; ++a)
    {
        const auto column = data.J.col(rows[a]);
        omega[a] = column.tail<3>();
        point_jacobian[a] = column.head<3>() + omega[a].cross(p);
    }
    // supporting rows run from the root, so a < b means a is in an
    // ancestor of (or the same joint as) b
    for (int b = 0; b < n; ++b)
    {
        const int jb = data.start_idx_v_fromRow[rows[b]];
        for (int a = 0; a <= b; ++a)
        {
            const bool same = data.start_idx_v_fromRow[rows[a]] == jb;
            const Eigen::Vector3d h = same
                ? Eigen::Vector3d(.5 * (omega[a].cross(point_jacobian[b]) +
                                        omega[b].cross(point_jacobian[a])))
                : Eigen::Vector3d(omega[a].cross(point_jacobian[b]));
            const double value = weight.dot(h);
            hess(rows[a], rows[b]) += value;
            if (a != b)
            {
                hess(rows[b], rows[a]) += value;
            }
        }
    }
}

void normalizeConfiguration(const pinocchio::Model &model, ilqr::Input q,
                            ilqr::Vector &normalized)
{
    if (q.size() != model.nq || !q.allFinite())
    {
        throw std::invalid_argument("invalid Pinocchio configuration");
    }
    normalized = q;
    pinocchio::normalize(model, normalized);
    if (!normalized.allFinite() ||
        !pinocchio::isNormalized(model, normalized, 1e-10))
    {
        throw std::invalid_argument(
            "invalid Pinocchio configuration quaternion");
    }
}

// Composite joints retain absolute coordinate indices in their child joints.
void scaleUnitCoordinates(const pinocchio::JointModel &joint, ilqr::Input q,
                          ilqr::MatrixOutput jacobian)
{
    if (const auto *composite =
            boost::get<pinocchio::JointModelComposite>(&joint.toVariant()))
    {
        for (const auto &child : composite->joints)
        {
            scaleUnitCoordinates(child, q, jacobian);
        }
        return;
    }
    const auto name = joint.shortname();
    int coordinates = 0;
    if (name.find("FreeFlyer") != std::string::npos ||
        name.find("Spherical") != std::string::npos)
    {
        coordinates = joint.nq() == joint.nv() + 1 ? 4 : 0;
    }
    else if (name.find("Planar") != std::string::npos ||
             (joint.nq() == 2 && joint.nv() == 1))
    {
        coordinates = 2;
    }
    if (coordinates)
    {
        const int offset = joint.idx_q() + joint.nq() - coordinates;
        jacobian.middleRows(offset, coordinates) *=
            q.segment(offset, coordinates).norm();
    }
}
// Immutable joint metadata is prepared once, outside derivative sweeps.
void rotationBlocks(const pinocchio::JointModel &joint,
                    std::vector<std::pair<int, int>> &blocks)
{
    if (const auto *composite =
            boost::get<pinocchio::JointModelComposite>(&joint.toVariant()))
    {
        for (const auto &child : composite->joints)
        {
            rotationBlocks(child, blocks);
        }
        return;
    }
    const auto name = joint.shortname();
    if ((name.find("FreeFlyer") != std::string::npos ||
         name.find("Spherical") != std::string::npos) &&
        joint.nq() == joint.nv() + 1)
    {
        blocks.emplace_back(joint.idx_v() + joint.nv() - 3, 3);
    }
    else if (name.find("Planar") != std::string::npos)
    {
        blocks.emplace_back(joint.idx_v() + 2, 1);
    }
}
std::vector<std::pair<int, int>>
rotationBlocks(const std::shared_ptr<const pinocchio::Model> &model)
{
    std::vector<std::pair<int, int>> result;
    if (model)
    {
        for (pinocchio::JointIndex i = 1; i < model->njoints; ++i)
        {
            rotationBlocks(model->joints[i], result);
        }
    }
    return result;
}
// dDifference's logarithm chart loses precision immediately at the pi cut.
// Keep the certified generic derivative solve there, including for composites.
bool nearRotationBranch(const std::vector<std::pair<int, int>> &blocks,
                        ilqr::Input gap)
{
    for (const auto &[offset, size] : blocks)
    {
        if (gap.segment(offset, size).norm() > std::acos(-1.) - 1e-5)
        {
            return true;
        }
    }
    return false;
}
// Standard non-composite joints with nq == nv (revolute, prismatic,
// translation, helical, universal, spherical ZYX) are Pinocchio vector
// spaces: integrate is coordinate-wise addition.
std::vector<int> vectorSpaceCoordinates(const pinocchio::Model &model)
{
    std::vector<int> result(model.nq, -1);
    for (pinocchio::JointIndex i = 1; i < model.njoints; ++i)
    {
        const auto &joint = model.joints[i];
        if (joint.nq() == 0 || joint.nq() != joint.nv() ||
            boost::get<pinocchio::JointModelComposite>(&joint.toVariant()) ||
            joint.shortname().find("Mimic") != std::string::npos)
        {
            continue;
        }
        for (int k = 0; k < joint.nq(); ++k)
        {
            result[joint.idx_q() + k] = joint.idx_v() + k;
        }
    }
    return result;
}
} // namespace

PinocchioConfiguration::PinocchioConfiguration(
    std::shared_ptr<const pinocchio::Model> m)
    : model(std::move(m)), _rotation_blocks(rotationBlocks(model))
{
    if (!model)
    {
        throw std::invalid_argument("null Pinocchio model");
    }
    _identity_coordinates = vectorSpaceCoordinates(*model);
}
void PinocchioConfiguration::identityCoordinates(
    std::vector<int> &tangent_index) const
{
    tangent_index = _identity_coordinates;
}
int PinocchioConfiguration::stateSize() const
{
    return model->nq;
}
int PinocchioConfiguration::tangentSize() const
{
    return model->nv;
}
void PinocchioConfiguration::neutral(ilqr::VectorOutput q) const
{
    q = pinocchio::neutral(*model);
}
void PinocchioConfiguration::integrate(ilqr::Input q, ilqr::Input v,
                                       ilqr::VectorOutput out) const
{
    pinocchio::integrate(*model, q, v, out);
}
void PinocchioConfiguration::difference(ilqr::Input a, ilqr::Input b,
                                        ilqr::VectorOutput out) const
{
    pinocchio::difference(*model, a, b, out);
}
void PinocchioConfiguration::retractionJacobian(ilqr::Input q,
                                                ilqr::MatrixOutput j) const
{
    // Extend the tangent chart to nonunit quaternion/complex coordinates.
    // Pinocchio's coefficient-wise Jacobian itself requires a normalized q.
    ilqr::Vector normalized;
    normalizeConfiguration(*model, q, normalized);
    j.setZero();
    pinocchio::integrateCoeffWiseJacobian(*model, normalized, j);
    for (pinocchio::JointIndex i = 1; i < model->njoints; ++i)
    {
        scaleUnitCoordinates(model->joints[i], q, j);
    }
}
void PinocchioConfiguration::retractionHessian(ilqr::Input q,
                                               ilqr::Input weights,
                                               ilqr::MatrixOutput hess) const
{
    // integrate() acts joint by joint, so cross-joint second derivatives
    // vanish, and so does the whole block of a joint whose storage weights
    // are zero or whose coordinates retract by plain addition.
    hess.setZero();
    ilqr::Vector d, pp, pm, mp, mm;
    for (pinocchio::JointIndex i = 1; i < model->njoints; ++i)
    {
        const auto &joint = model->joints[i];
        const int iq = joint.idx_q(), nq = joint.nq(), iv = joint.idx_v(),
                  nv = joint.nv();
        if (nv == 0 || weights.segment(iq, nq).isZero(0))
        {
            continue;
        }
        bool linear = true;
        for (int k = 0; k < nq && linear; ++k)
        {
            linear = _identity_coordinates[iq + k] >= 0;
        }
        if (linear)
        {
            continue;
        }
        ilqr::CompatibilityDiagnostics::hit(
            this, ilqr::CompatibilityKind::NumericalCurvature);
        if (!d.size())
        {
            d.setZero(model->nv);
            pp.resize(model->nq);
            pm.resize(model->nq);
            mp.resize(model->nq);
            mm.resize(model->nq);
        }
        const double eps = 1e-4;
        const auto w = weights.segment(iq, nq);
        for (int a = 0; a < nv; ++a)
        {
            for (int b = 0; b <= a; ++b)
            {
                d.setZero();
                d(iv + a) += eps;
                d(iv + b) += eps;
                integrate(q, d, pp);
                d(iv + b) -= 2 * eps;
                integrate(q, d, pm);
                d(iv + a) -= 2 * eps;
                integrate(q, d, mm);
                d(iv + b) += 2 * eps;
                integrate(q, d, mp);
                const double h =
                    w.dot(pp.segment(iq, nq) - pm.segment(iq, nq) -
                          mp.segment(iq, nq) + mm.segment(iq, nq)) /
                    (4 * eps * eps);
                hess(iv + a, iv + b) = hess(iv + b, iv + a) = h;
            }
        }
    }
}
void PinocchioConfiguration::tangentProjection(
    ilqr::Input q, ilqr::MatrixOutput projection) const
{
    // Configuration integration is a product over joints. Its coefficient
    // Jacobian is block diagonal, so solve each joint Gram matrix separately
    // instead of factoring a robot-wide nv x nv matrix at every native call.
    ilqr::Matrix R(model->nq, model->nv);
    retractionJacobian(q, R);
    projection.setZero();
    for (pinocchio::JointIndex i = 1; i < model->njoints; ++i)
    {
        const auto &joint = model->joints[i];
        if (joint.nv() == 0)
        {
            continue;
        }
        auto block =
            R.block(joint.idx_q(), joint.idx_v(), joint.nq(), joint.nv());
        auto out = projection.block(joint.idx_v(), joint.idx_q(), joint.nv(),
                                    joint.nq());
        if (joint.nv() == 1)
        {
            out = block.transpose() / block.squaredNorm();
        }
        else
        {
            out = (block.transpose() * block).ldlt().solve(block.transpose());
        }
    }
}
void PinocchioConfiguration::differenceJacobians(ilqr::Input a, ilqr::Input b,
                                                 ilqr::MatrixOutput A,
                                                 ilqr::MatrixOutput B) const
{
    A.setZero();
    B.setZero();
    pinocchio::dDifference(*model, a, b, A, pinocchio::ARG0);
    pinocchio::dDifference(*model, a, b, B, pinocchio::ARG1);
}

void PinocchioConfiguration::defectBlocks(
    std::vector<ilqr::DefectBlock> &blocks) const
{
    for (pinocchio::JointIndex i = 1; i < model->njoints; ++i)
    {
        const auto &joint = model->joints[i];
        if (joint.nv())
        {
            blocks.push_back({joint.idx_v(), joint.nv(), false});
        }
    }
}

bool PinocchioConfiguration::defectTransport(ilqr::Input stored,
                                             ilqr::Input predicted,
                                             ilqr::Input gap,
                                             ilqr::MatrixOutput transport) const
{
    // The analytical identity requires normalized bases. Keep the certified
    // legacy solve when storage coordinates are accepted off the manifold.
    if (!pinocchio::isNormalized(*model, stored, 1e-10) ||
        !pinocchio::isNormalized(*model, predicted, 1e-10))
    {
        ilqr::CompatibilityDiagnostics::hit(
            this, ilqr::CompatibilityKind::GenericTransport);
        return false;
    }

    if (nearRotationBranch(_rotation_blocks, gap))
    {
        ilqr::CompatibilityDiagnostics::hit(
            this, ilqr::CompatibilityKind::GenericTransport);
        return false;
    }
    transport.setZero();
    pinocchio::dIntegrate(*model, predicted, -gap, transport, pinocchio::ARG0);
    return true;
}
void PinocchioConfiguration::applyDefectTransport(ilqr::Input stored,
                                                  ilqr::Input predicted,
                                                  ilqr::Input gap,
                                                  ilqr::MatrixInput transport,
                                                  ilqr::MatrixOutput A,
                                                  ilqr::MatrixOutput B) const
{
    if (!pinocchio::isNormalized(*model, stored, 1e-10) ||
        !pinocchio::isNormalized(*model, predicted, 1e-10) ||
        nearRotationBranch(_rotation_blocks, gap))
    {
        StateSpace::applyDefectTransport(stored, predicted, gap, transport, A,
                                         B);
        return;
    }
    // The space is shared across solver threads: per-thread scratch.
    thread_local ilqr::Vector negative_gap;
    negative_gap = -gap;
    pinocchio::dIntegrateTransport(*model, predicted, negative_gap, A,
                                   pinocchio::ARG0);
    pinocchio::dIntegrateTransport(*model, predicted, negative_gap, B,
                                   pinocchio::ARG0);
}

// Every Pinocchio joint group (vector spaces, SO(2), SO(3), SE(2), SE(3) and
// their products) has difference = log(stored^-1 predicted) with right
// integration, so D_from = -J_l(gap)^-1 and the defect J_l(gap) gap = gap,
// since ad_gap gap = 0. Same validity domain as the analytical transport.
bool PinocchioConfiguration::analyticalDefect(ilqr::Input stored,
                                              ilqr::Input predicted,
                                              ilqr::Input gap,
                                              ilqr::VectorOutput defect) const
{
    if (!pinocchio::isNormalized(*model, stored, 1e-10) ||
        !pinocchio::isNormalized(*model, predicted, 1e-10) ||
        nearRotationBranch(_rotation_blocks, gap))
    {
        return false;
    }
    defect = gap;
    return true;
}

PinocchioStep::PinocchioStep(std::shared_ptr<const PinocchioConfiguration> s,
                             double dt)
    : TangentDynamics(s, s ? s->tangentSize() : 0), _space(std::move(s)),
      _dt(dt), _A(_space->model->nv, _space->model->nv), _B(_A),
      _configuration(_space->model->nq)
{
    if (!std::isfinite(dt) || dt <= 0)
    {
        throw std::invalid_argument(
            "integration dt must be finite and positive");
    }
}
std::unique_ptr<ilqr::Function> PinocchioStep::clone() const
{
    return std::make_unique<PinocchioStep>(_space, _dt);
}
void PinocchioStep::evaluateImpl(ilqr::Input z, ilqr::VectorOutput out)
{
    normalizeConfiguration(*_space->model, z.head(_space->model->nq),
                           _configuration);
    _delta.noalias() = _dt * z.tail(_space->model->nv);
    _space->integrate(_configuration, _delta, out);
}
void PinocchioStep::tangentOutputLinearization(ilqr::Input z,
                                               ilqr::VectorOutput value,
                                               ilqr::MatrixOutput j)
{
    const auto &m = *_space->model;
    _A.setZero();
    _B.setZero();
    evaluateImpl(z, value);
    pinocchio::dIntegrate(m, _configuration, _delta, _A, pinocchio::ARG0);
    pinocchio::dIntegrate(m, _configuration, _delta, _B, pinocchio::ARG1);
    j.leftCols(m.nv) = _A;
    j.rightCols(m.nv) = _dt * _B;
}

PinocchioModelWorkspace::PinocchioModelWorkspace(
    std::shared_ptr<const pinocchio::Model> model)
    : PinocchioModelWorkspace(checkedModel(std::move(model)),
                              std::make_shared<const int>(0))
{
}

PinocchioModelWorkspace::PinocchioModelWorkspace(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const int> identity)
    : _model(checkedModel(std::move(model))), _identity(std::move(identity)),
      _data(*_model)
{
}

std::shared_ptr<PinocchioModelWorkspace>
PinocchioModelWorkspace::cloneEmpty() const
{
    return std::shared_ptr<PinocchioModelWorkspace>(
        new PinocchioModelWorkspace(_model, _identity));
}

std::shared_ptr<PinocchioModelWorkspace> PinocchioModelWorkspace::forContext(
    const std::shared_ptr<ilqr::EvaluationContext> &context) const
{
    if (!context)
    {
        throw std::invalid_argument(
            "Pinocchio workspace requires an evaluation context");
    }
    return context->shareObject<PinocchioModelWorkspace>(
        identity(),
        [this]
        {
            return cloneEmpty();
        });
}

bool PinocchioModelWorkspace::same(const Eigen::VectorXd &cached,
                                   ilqr::Input value, bool valid) const
{
    return valid && cached.size() == value.size() &&
        std::memcmp(cached.data(), value.data(),
                    value.size() * sizeof(double)) == 0;
}

void PinocchioModelWorkspace::invalidate()
{
    _has_q = _positions = _frames = _jacobians = false;
    _has_v = _velocity = _acceleration = _velocity_derivatives = _derivatives =
        false;
}

// Placements, frame placements and joint Jacobians depend on q only, and
// every Pinocchio algorithm recomputes oMi by the same products. They remain
// valid when a later pass rewrites them for the same q.
void PinocchioModelWorkspace::resetForConfiguration(ilqr::Input q)
{
    if (q.size() != _model->nq || !q.allFinite())
    {
        throw std::invalid_argument("invalid Pinocchio configuration");
    }
    if (!same(_input_q, q, _has_q))
    {
        normalizeConfiguration(*_model, q, _candidate_q);
        _q = _candidate_q;
        _input_q = q;
        invalidate();
        _has_q = true;
    }
}

// Velocity-level data (data.v, ov, dVdq, dJ) is valid for _v only. Writing
// another velocity invalidates everything derived from the previous one.
void PinocchioModelWorkspace::setVelocity(ilqr::Input v)
{
    if (!same(_v, v, _has_v))
    {
        _v = v;
        _has_v = true;
        _velocity = _acceleration = _velocity_derivatives = _derivatives =
            false;
    }
}

void PinocchioModelWorkspace::setAcceleration(ilqr::Input a)
{
    if (!same(_a, a, _acceleration || _derivatives))
    {
        _a = a;
        _acceleration = _derivatives = false;
    }
}

void PinocchioModelWorkspace::checkMotion(ilqr::Input v, ilqr::Input a) const
{
    if (v.size() != _model->nv || a.size() != _model->nv || !v.allFinite() ||
        !a.allFinite())
    {
        throw std::invalid_argument(
            "invalid Pinocchio velocity or acceleration");
    }
}

void PinocchioModelWorkspace::ensurePositions(ilqr::Input q)
{
    resetForConfiguration(q);
    if (!_positions)
    {
        pinocchio::forwardKinematics(*_model, _data, _q);
        ++_counters.forward_kinematics;
        _positions = true;
    }
}

void PinocchioModelWorkspace::ensureVelocity(ilqr::Input q, ilqr::Input v)
{
    resetForConfiguration(q);
    if (v.size() != _model->nv || !v.allFinite())
    {
        throw std::invalid_argument("invalid Pinocchio velocity");
    }
    setVelocity(v);
    if (!_velocity)
    {
        pinocchio::forwardKinematics(*_model, _data, _q, v);
        ++_counters.forward_kinematics;
        _positions = _velocity = true;
    }
}

void PinocchioModelWorkspace::ensureAcceleration(ilqr::Input q, ilqr::Input v,
                                                 ilqr::Input a)
{
    resetForConfiguration(q);
    checkMotion(v, a);
    setVelocity(v);
    setAcceleration(a);
    if (!_acceleration)
    {
        pinocchio::forwardKinematics(*_model, _data, _q, v, a);
        ++_counters.forward_kinematics;
        _positions = _velocity = _acceleration = true;
    }
}

void PinocchioModelWorkspace::ensureFramePlacements(ilqr::Input q)
{
    ensurePositions(q);
    if (!_frames)
    {
        pinocchio::updateFramePlacements(*_model, _data);
        ++_counters.frame_placements;
        _frames = true;
    }
}

void PinocchioModelWorkspace::ensureJointJacobians(ilqr::Input q)
{
    ensurePositions(q);
    if (!_jacobians)
    {
        // This overload uses the already populated joint placements and avoids
        // repeating forward kinematics when a prior native call used the same
        // q.
        pinocchio::computeJointJacobians(*_model, _data);
        ++_counters.joint_jacobians;
        _jacobians = true;
    }
}

void PinocchioModelWorkspace::ensureKinematicsDerivatives(ilqr::Input q,
                                                          ilqr::Input v,
                                                          ilqr::Input a)
{
    resetForConfiguration(q);
    checkMotion(v, a);
    setVelocity(v);
    setAcceleration(a);
    if (!_derivatives)
    {
        pinocchio::computeForwardKinematicsDerivatives(*_model, _data, _q, v,
                                                       a);
        ++_counters.kinematics_derivatives;
        _positions = _jacobians = _velocity = _acceleration =
            _velocity_derivatives = _derivatives = true;
    }
}

void PinocchioModelWorkspace::ensureVelocityDerivatives(ilqr::Input q,
                                                        ilqr::Input v)
{
    resetForConfiguration(q);
    if (v.size() != _model->nv || !v.allFinite())
    {
        throw std::invalid_argument("invalid Pinocchio velocity");
    }
    setVelocity(v);
    if (!_velocity_derivatives)
    {
        ensureKinematicsDerivatives(q, v, Eigen::VectorXd::Zero(_model->nv));
    }
}

void PinocchioModelWorkspace::inverseDynamics(ilqr::Input q, ilqr::Input v,
                                              ilqr::Input a,
                                              const ForceVector &fext)
{
    resetForConfiguration(q);
    checkMotion(v, a);
    // rnea rewrites liMi (q only) and data.v, but not oMi, J, oMf or data.a.
    setVelocity(v);
    pinocchio::rnea(*_model, _data, _q, v, a, fext);
    ++_counters.inverse_dynamics;
    _velocity = _velocity || _positions;
}

void PinocchioModelWorkspace::inverseDynamicsDerivatives(
    ilqr::Input q, ilqr::Input v, ilqr::Input a, const ForceVector &fext)
{
    resetForConfiguration(q);
    checkMotion(v, a);
    setVelocity(v);
    setAcceleration(a);
    _data.dtau_dq.setZero();
    _data.dtau_dv.setZero();
    _data.M.setZero();
    pinocchio::computeRNEADerivatives(*_model, _data, _q, v, a, fext);
    ++_counters.inverse_dynamics_derivatives;
    // The forward pass fills the same placements, joint Jacobians, velocity,
    // acceleration and velocity derivatives as the kinematic algorithms. Its
    // dAdq includes gravity, so acceleration derivatives stay invalid.
    _positions = _jacobians = _velocity = _acceleration =
        _velocity_derivatives = true;
    _derivatives = false;
}

PinocchioFrameFunction::PinocchioFrameFunction(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const ilqr::StateSpace> configuration,
    std::shared_ptr<const ilqr::StateSpace> input_space,
    std::vector<std::string> frames, int output_size,
    std::shared_ptr<PinocchioModelWorkspace> workspace)
    : TangentFunction(std::move(input_space), output_size),
      _model(checkedModel(std::move(model))),
      _configuration(checkedSpace(std::move(configuration), _model)),
      _workspace_prototype(
          workspace ? std::move(workspace)
                    : std::make_shared<PinocchioModelWorkspace>(_model)),
      _workspace(_workspace_prototype), _names(std::move(frames)),
      _frame_jacobian(6, _model->nv)
{
    if (&_workspace_prototype->model() != _model.get())
    {
        throw std::invalid_argument(
            "Pinocchio workspace belongs to a different model");
    }
    if (_names.empty())
    {
        throw std::invalid_argument("at least one frame is required");
    }
    for (const auto &frame : _names)
    {
        if (!_model->existFrame(frame))
        {
            throw std::invalid_argument("unknown Pinocchio frame: " + frame);
        }
        _frames.push_back(_model->getFrameId(frame));
    }
}

void PinocchioFrameFunction::setEvaluationContext(
    const std::shared_ptr<ilqr::EvaluationContext> &context)
{
    _workspace = context ? _workspace_prototype->forContext(context)
                         : _workspace_prototype;
}
void PinocchioFrameFunction::prepare(ilqr::Input q, bool derivatives)
{
    if (derivatives)
    {
        _workspace->ensureJointJacobians(q);
    }
    _workspace->ensureFramePlacements(q);
}
void PinocchioFrameFunction::frameJacobian(pinocchio::FrameIndex frame)
{
    _frame_jacobian.setZero();
    pinocchio::getFrameJacobian(*_model, _workspace->data(), frame,
                                pinocchio::LOCAL_WORLD_ALIGNED,
                                _frame_jacobian);
}

PinocchioFramePositions::PinocchioFramePositions(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const ilqr::StateSpace> configuration,
    std::vector<std::string> frames,
    std::shared_ptr<PinocchioModelWorkspace> workspace)
    : PinocchioFrameFunction(model, configuration,
                             checkedSpace(configuration, checkedModel(model)),
                             frames, static_cast<int>(3 * frames.size()),
                             std::move(workspace)),
      _exact_hessian(exactHessianJoints(*_model))
{
}
std::unique_ptr<ilqr::Function> PinocchioFramePositions::clone() const
{
    return std::make_unique<PinocchioFramePositions>(
        _model, _configuration, _names, _workspace_prototype->cloneEmpty());
}
void PinocchioFramePositions::evaluateImpl(ilqr::Input q,
                                           ilqr::VectorOutput out)
{
    prepare(q, false);
    const int count = _frames.size();
    for (int i = 0; i < count; ++i)
    {
        const auto &p = _workspace->data().oMf[_frames[i]].translation();
        out[i] = p.x();
        out[count + i] = p.y();
        out[2 * count + i] = p.z();
    }
}
void PinocchioFramePositions::tangentJacobian(ilqr::Input q,
                                              ilqr::MatrixOutput jac)
{
    prepare(q, true);
    const int count = _frames.size();
    for (int i = 0; i < count; ++i)
    {
        frameJacobian(_frames[i]);
        for (int axis = 0; axis < 3; ++axis)
        {
            jac.row(axis * count + i) = _frame_jacobian.row(axis);
        }
    }
}

void PinocchioFramePositions::tangentWeightedHessian(ilqr::Input q,
                                                     ilqr::Input w,
                                                     ilqr::MatrixOutput hess)
{
    prepare(q, true);
    hess.setZero();
    const int count = _frames.size();
    for (int i = 0; i < count; ++i)
    {
        addPointHessian(*_model, _workspace->data(), _frames[i],
                        Eigen::Vector3d(w[i], w[count + i], w[2 * count + i]),
                        _omega, _point_jacobian, hess);
    }
}

PinocchioFramePose::PinocchioFramePose(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const ilqr::StateSpace> configuration, std::string frame,
    std::shared_ptr<PinocchioModelWorkspace> workspace)
    : PinocchioFrameFunction(model, configuration,
                             checkedSpace(configuration, checkedModel(model)),
                             {std::move(frame)}, 7, std::move(workspace))
{
}
std::unique_ptr<ilqr::Function> PinocchioFramePose::clone() const
{
    return std::make_unique<PinocchioFramePose>(
        _model, _configuration, _names[0], _workspace_prototype->cloneEmpty());
}
void PinocchioFramePose::evaluateImpl(ilqr::Input q, ilqr::VectorOutput out)
{
    prepare(q, false);
    const auto &pose = _workspace->data().oMf[_frames[0]];
    out.head<3>() = pose.translation();
    out.tail<4>() = Eigen::Quaterniond(pose.rotation()).coeffs();
}
void PinocchioFramePose::tangentJacobian(ilqr::Input q, ilqr::MatrixOutput jac)
{
    prepare(q, true);
    frameJacobian(_frames[0]);
    const Eigen::Quaterniond orientation(
        _workspace->data().oMf[_frames[0]].rotation());
    Eigen::Matrix<double, 4, 3> derivative;
    derivative.topRows<3>() = .5 *
        (orientation.w() * Eigen::Matrix3d::Identity() -
         pinocchio::skew(orientation.vec()));
    derivative.bottomRows<1>() = -.5 * orientation.vec().transpose();
    jac.topRows<3>() = _frame_jacobian.topRows<3>();
    jac.bottomRows<4>().noalias() =
        derivative * _frame_jacobian.bottomRows<3>();
}

namespace
{
std::shared_ptr<const ilqr::StateSpace>
poseErrorInput(const std::shared_ptr<const pinocchio::Model> &model,
               const std::shared_ptr<const ilqr::StateSpace> &configuration)
{
    return std::make_shared<ilqr::ProductSpace>(
        std::vector<std::shared_ptr<const ilqr::StateSpace>>{
            checkedSpace(configuration, checkedModel(model)),
            std::make_shared<ilqr::EuclideanSpace>(7)});
}
Eigen::Quaterniond targetQuaternion(ilqr::Input target)
{
    if (!target.allFinite())
    {
        throw std::invalid_argument("pose target must be finite");
    }
    Eigen::Quaterniond quat;
    quat.coeffs() = target.tail<4>();
    if (quat.norm() < 1e-12)
    {
        throw std::invalid_argument("pose target quaternion must be nonzero");
    }
    quat.normalize();
    return quat;
}

// Error log(E) with E = R_t(c)' R exp(xi), at xi = 0, c the target
// quaternion coordinates (xyzw, any nonzero norm). Writes the 7x7 Hessian of
// weight' log(E) in (xi, c) and returns its xi-gradient Jlog(E)' weight.
//
// Every perturbation is a right perturbation x of E0 = R_t' R:
//  - xi: x = xi exactly;
//  - c: R_t(c) = R_t exp(eta), so E = E0 exp(a) exp(xi), a = -E0' eta,
//    x = a + xi + 1/2 a x xi + O(3) (Baker-Campbell-Hausdorff); with
//    p = u0* (x) c (u0 = c0 / |c0|), eta = 2 atan2(|v_p|, w_p) v_p / |v_p|
//    = 2 v_p / w_p + O(3), v_p = V dc, w_p = |c0| + u0' dc.
// The log itself: grad_x weight' log(E0 exp x) = Jr(x)' h(log(E0 exp x)),
// h(e) = Jlog' weight = a weight - 1/2 e x weight + b e (e' weight), with
// a = (t/2) cot(t/2), b = (1 - a) / t^2, t = |e|; so at x = 0
//   H_x = -1/2 [h]x + (dh/de) Jlog(E0).
Eigen::Vector3d logCurvature(ilqr::Input quaternion,
                             const Eigen::Matrix3d &rotation,
                             const Eigen::Vector3d &weight,
                             Eigen::Matrix<double, 7, 7> &hessian)
{
    Eigen::Quaterniond orientation;
    orientation.coeffs() = quaternion;
    const double norm = orientation.norm();
    orientation.normalize();
    const Eigen::Matrix3d error =
        orientation.toRotationMatrix().transpose() * rotation;
    double t = 0;
    const Eigen::Vector3d e = pinocchio::log3(error, t);

    // a, b and (da/dt)/t, (db/dt)/t; series below .2 (no cancellation)
    double a, b, da, db;
    const double t2 = t * t;
    if (t < .2)
    {
        a = 1 - t2 * (1. / 12 + t2 * (1. / 720 + t2 * (1. / 30240 + t2 / 1209600)));
        b = 1. / 12 + t2 * (1. / 720 + t2 * (1. / 30240 + t2 * (1. / 1209600 + t2 / 47900160)));
        da = -(1. / 6 + t2 * (1. / 180 + t2 * (1. / 5040 + t2 / 151200)));
        db = 1. / 360 + t2 * (1. / 7560 + t2 * (1. / 201600 + t2 / 5987520));
    }
    else
    {
        const double half = .5 * t, s = std::sin(half);
        a = half * std::cos(half) / s;
        b = (1 - a) / t2;
        da = (.5 * std::cos(half) / s - .25 * t / (s * s)) / t;
        db = -(da + 2 * b) / t2;
    }
    const Eigen::Matrix3d jlog = a * Eigen::Matrix3d::Identity() +
        .5 * pinocchio::skew(e) + b * e * e.transpose();
    const Eigen::Vector3d u = jlog.transpose() * weight;
    const double ew = e.dot(weight);
    Eigen::Matrix3d dh = da * weight * e.transpose() +
        .5 * pinocchio::skew(weight) +
        b * (ew * Eigen::Matrix3d::Identity() + e * weight.transpose()) +
        db * ew * e * e.transpose();
    const Eigen::Matrix3d hx = -.5 * pinocchio::skew(u) + dh * jlog;

    // target: d eta / dc = 2 V / |c|, V = [w I - [v]x, -v] of u0
    Eigen::Matrix<double, 3, 4> V;
    V.leftCols<3>() = orientation.w() * Eigen::Matrix3d::Identity() -
        pinocchio::skew(orientation.vec());
    V.rightCols<1>() = -orientation.vec();
    const Eigen::Matrix<double, 3, 4> A = -error.transpose() * (2. / norm) * V;
    Eigen::Matrix<double, 3, 7> X;
    X.leftCols<3>().setIdentity();
    X.rightCols<4>() = A;
    hessian.noalias() = X.transpose() * hx * X;
    // 1/2 a x xi: d2 (u' x) / dc_i dxi_j = 1/2 (u x A_i)_j
    const Eigen::Matrix<double, 3, 4> mixed = .5 * pinocchio::skew(u) * A;
    hessian.topRightCorner<3, 4>() += mixed;
    hessian.bottomLeftCorner<4, 3>() += mixed.transpose();
    // second order of eta: sum_k s_k d2 eta_k, s = -E0 u
    const Eigen::Vector4d vs = V.transpose() * (-error * u);
    hessian.bottomRightCorner<4, 4>() -=
        2. / (norm * norm) *
        (vs * orientation.coeffs().transpose() +
         orientation.coeffs() * vs.transpose());
    hessian = (.5 * (hessian + hessian.transpose())).eval();
    return u;
}
} // namespace

PinocchioFramePoseError::PinocchioFramePoseError(
    std::shared_ptr<const pinocchio::Model> model,
    std::shared_ptr<const ilqr::StateSpace> configuration, std::string frame,
    std::shared_ptr<PinocchioModelWorkspace> workspace)
    : PinocchioFrameFunction(model, configuration,
                             poseErrorInput(model, configuration),
                             {std::move(frame)}, 6, std::move(workspace)),
      _exact_hessian(exactHessianJoints(*_model))
{
}
std::unique_ptr<ilqr::Function> PinocchioFramePoseError::clone() const
{
    return std::make_unique<PinocchioFramePoseError>(
        _model, _configuration, _names[0], _workspace_prototype->cloneEmpty());
}
void PinocchioFramePoseError::evaluateImpl(ilqr::Input z,
                                           ilqr::VectorOutput out)
{
    const auto target = z.tail<7>();
    const auto orientation = targetQuaternion(target);
    prepare(z.head(_model->nq), false);
    const auto &pose = _workspace->data().oMf[_frames[0]];
    out.head<3>() = pose.translation() - target.head<3>();
    const Eigen::Matrix3d error =
        orientation.toRotationMatrix().transpose() * pose.rotation();
    out.tail<3>() = pinocchio::log3(error);
}
void PinocchioFramePoseError::tangentJacobian(ilqr::Input z,
                                              ilqr::MatrixOutput jac)
{
    const auto target = z.tail<7>();
    const auto orientation = targetQuaternion(target);
    prepare(z.head(_model->nq), true);
    frameJacobian(_frames[0]);
    const auto &rotation = _workspace->data().oMf[_frames[0]].rotation();
    const Eigen::Matrix3d error =
        orientation.toRotationMatrix().transpose() * rotation;
    Eigen::Matrix3d log_jacobian;
    pinocchio::Jlog3(error, log_jacobian);
    jac.setZero();
    jac.topLeftCorner(3, _model->nv) = _frame_jacobian.topRows<3>();
    jac.block(3, 0, 3, _model->nv).noalias() =
        log_jacobian * rotation.transpose() * _frame_jacobian.bottomRows<3>();
    jac.block<3, 3>(0, _model->nv) = -Eigen::Matrix3d::Identity();
    Eigen::Matrix<double, 3, 4> quaternion_projection;
    quaternion_projection.leftCols<3>() =
        orientation.w() * Eigen::Matrix3d::Identity() -
        pinocchio::skew(orientation.vec());
    quaternion_projection.rightCols<1>() = -orientation.vec();
    quaternion_projection *= 2. / target.tail<4>().norm();
    jac.block(3, _model->nv + 3, 3, 4).noalias() =
        -log_jacobian * error.transpose() * quaternion_projection;
}

void PinocchioFramePoseError::tangentWeightedHessian(ilqr::Input z,
                                                     ilqr::Input w,
                                                     ilqr::MatrixOutput hess)
{
    const int nv = _model->nv;
    const auto target = z.tail<7>();
    prepare(z.head(_model->nq), true);
    const auto &model = *_model;
    const auto &data = _workspace->data();
    const auto frame = _frames[0];
    const Eigen::Matrix3d rotation = data.oMf[frame].rotation();
    hess.setZero();

    // position: p - target, linear in the target
    addPointHessian(model, data, frame, w.head<3>(), _omega, _point_jacobian,
                    hess);

    const Eigen::Vector3d weight = w.tail<3>();
    if (weight.isZero(0))
    {
        return;
    }
    // Curvature of weight' log(R_t(c)' R exp(xi)) in (xi, c), c the target
    // quaternion coordinates (xyzw, normalized inside), at xi = 0.
    Eigen::Matrix<double, 7, 7> curvature;
    const Eigen::Vector3d first =
        logCurvature(target.tail<4>(), rotation, weight, curvature);

    // xi = Phi delta + 1/2 sum_{a<b} (phi_a x phi_b) delta_a delta_b, phi the
    // body angular Jacobian columns, a in a strict ancestor joint of b (one
    // joint integrates by a single exponential: no cross term).
    const auto joint = model.frames[frame].parent;
    if (joint == 0)
    {
        hess.block<4, 4>(nv + 3, nv + 3) = curvature.bottomRightCorner<4, 4>();
        return;
    }
    const auto &rows = data.supports_fromRow[model.joints[joint].idx_v() +
                                             model.joints[joint].nv() - 1];
    const int n = rows.size();
    auto &phi = _phi;
    phi.resize(3, n);
    for (int a = 0; a < n; ++a)
    {
        phi.col(a).noalias() =
            rotation.transpose() * data.J.col(rows[a]).tail<3>();
    }
    auto &product = _product;
    product.resize(3, n);
    product.noalias() = curvature.topLeftCorner<3, 3>() * phi;
    auto &quadratic = _quadratic;
    quadratic.resize(n, n);
    quadratic.noalias() = phi.transpose() * product;
    auto &mixed = _mixed;
    mixed.resize(n, 4);
    mixed.noalias() = phi.transpose() * curvature.topRightCorner<3, 4>();
    for (int b = 0; b < n; ++b)
    {
        const int jb = data.start_idx_v_fromRow[rows[b]];
        for (int a = 0; a < n; ++a)
        {
            hess(rows[a], rows[b]) += quadratic(a, b);
        }
        for (int a = 0; a < b; ++a)
        {
            if (data.start_idx_v_fromRow[rows[a]] == jb)
            {
                continue;
            }
            const double value =
                .5 * first.dot(phi.col(a).cross(phi.col(b)));
            hess(rows[a], rows[b]) += value;
            hess(rows[b], rows[a]) += value;
        }
        hess.block<1, 4>(rows[b], nv + 3) = mixed.row(b);
        hess.block<4, 1>(nv + 3, rows[b]) = mixed.row(b).transpose();
    }
    hess.block<4, 4>(nv + 3, nv + 3) = curvature.bottomRightCorner<4, 4>();
}
} // namespace horizon::kinematics
