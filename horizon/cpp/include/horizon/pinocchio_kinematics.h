#ifndef HORIZON_PINOCCHIO_KINEMATICS_H
#define HORIZON_PINOCCHIO_KINEMATICS_H
#ifndef HORIZON_WITH_PINOCCHIO
#error "Enable HORIZON_WITH_PINOCCHIO to use native Pinocchio kinematics"
#endif
#include "ilqr/state_space.h"
#include <map>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <string>
#include <vector>

namespace horizon::kinematics
{
/** Configuration manifold and native generalized-velocity integration. */
class PinocchioConfiguration final : public ilqr::StateSpace
{
  public:
    explicit PinocchioConfiguration(
        std::shared_ptr<const pinocchio::Model> model);
    int stateSize() const override;
    int tangentSize() const override;
    void neutral(ilqr::VectorOutput q) const override;
    void integrate(ilqr::Input q, ilqr::Input v,
                   ilqr::VectorOutput out) const override;
    void difference(ilqr::Input a, ilqr::Input b,
                    ilqr::VectorOutput out) const override;
    void retractionJacobian(ilqr::Input q, ilqr::MatrixOutput j) const override;
    /** Block diagonal by joint. Vector-space joints contribute exactly zero;
     * other joints with nonzero weights use finite differences on their own
     * tangent block only. */
    void retractionHessian(ilqr::Input q, ilqr::Input weights,
                           ilqr::MatrixOutput hess) const override;
    void tangentProjection(ilqr::Input q,
                           ilqr::MatrixOutput projection) const override;
    void differenceJacobians(ilqr::Input a, ilqr::Input b, ilqr::MatrixOutput A,
                             ilqr::MatrixOutput B) const override;
    void defectBlocks(std::vector<ilqr::DefectBlock> &blocks) const override;
    void identityCoordinates(std::vector<int> &tangent_index) const override;
    bool defectTransport(ilqr::Input stored, ilqr::Input predicted,
                         ilqr::Input gap,
                         ilqr::MatrixOutput transport) const override;
    void applyDefectTransport(ilqr::Input stored, ilqr::Input predicted,
                              ilqr::Input gap, ilqr::MatrixInput transport,
                              ilqr::MatrixOutput A,
                              ilqr::MatrixOutput B) const override;
    bool analyticalDefect(ilqr::Input stored, ilqr::Input predicted,
                          ilqr::Input gap,
                          ilqr::VectorOutput defect) const override;
    std::shared_ptr<const pinocchio::Model> model;

  private:
    const std::vector<std::pair<int, int>> _rotation_blocks;
    std::vector<int> _identity_coordinates;
};

class PinocchioStep final : public ilqr::TangentDynamics
{
  public:
    PinocchioStep(std::shared_ptr<const PinocchioConfiguration> space,
                  double dt);
    std::unique_ptr<ilqr::Function> clone() const override;

  private:
    void evaluateImpl(ilqr::Input z, ilqr::VectorOutput out) override;
    void tangentOutputLinearization(ilqr::Input z, ilqr::VectorOutput value,
                                    ilqr::MatrixOutput j) override;
    std::shared_ptr<const PinocchioConfiguration> _space;
    double _dt;
    ilqr::Matrix _A, _B;
    ilqr::Vector _configuration, _delta;
};

/** Node-local cached Pinocchio Data. Pass the same prototype to native
 * functions that need the same robot state; their EvaluationContext clones
 * and shares one Data workspace per shooting node. Configuration quaternions
 * are normalized before evaluation, including at off-manifold NLP trials.
 */
class PinocchioModelWorkspace
{
  public:
    explicit PinocchioModelWorkspace(
        std::shared_ptr<const pinocchio::Model> model);
    std::shared_ptr<PinocchioModelWorkspace> cloneEmpty() const;
    std::shared_ptr<PinocchioModelWorkspace>
    forContext(const std::shared_ptr<ilqr::EvaluationContext> &context) const;
    const void *identity() const
    {
        return _identity.get();
    }
    const pinocchio::Model &model() const
    {
        return *_model;
    }
    pinocchio::Data &data()
    {
        return _data;
    }
    void ensurePositions(ilqr::Input q);
    void ensureVelocity(ilqr::Input q, ilqr::Input v);
    void ensureAcceleration(ilqr::Input q, ilqr::Input v, ilqr::Input a);
    void ensureFramePlacements(ilqr::Input q);
    void ensureJointJacobians(ilqr::Input q);
    void ensureKinematicsDerivatives(ilqr::Input q, ilqr::Input v,
                                     ilqr::Input a);
    /** Joint Jacobians, ov, dVdq and dJ at (q, v), for velocity derivatives.
     * Filled by either kinematics or RNEA derivatives at the same (q, v). */
    void ensureVelocityDerivatives(ilqr::Input q, ilqr::Input v);
    using ForceVector = pinocchio::container::aligned_vector<pinocchio::Force>;
    /** data().tau = rnea(q, v, a, fext), with joint-local external forces. */
    void inverseDynamics(ilqr::Input q, ilqr::Input v, ilqr::Input a,
                         const ForceVector &fext);
    /** computeRNEADerivatives(q, v, a, fext): data().tau, dtau_dq, dtau_dv
     * and the upper triangle of M. Placements, joint Jacobians and
     * velocity-level kinematics remain cached for other functions. */
    void inverseDynamicsDerivatives(ilqr::Input q, ilqr::Input v,
                                    ilqr::Input a, const ForceVector &fext);
    void invalidate();
    struct Counters
    {
        int forward_kinematics = 0, frame_placements = 0, joint_jacobians = 0,
            kinematics_derivatives = 0, inverse_dynamics = 0,
            inverse_dynamics_derivatives = 0;
    };
    const Counters &counters() const
    {
        return _counters;
    }

  private:
    PinocchioModelWorkspace(std::shared_ptr<const pinocchio::Model> model,
                            std::shared_ptr<const int> identity);
    bool same(const Eigen::VectorXd &cached, ilqr::Input value,
              bool valid) const;
    void resetForConfiguration(ilqr::Input q);
    void setVelocity(ilqr::Input v);
    void setAcceleration(ilqr::Input a);
    void checkMotion(ilqr::Input v, ilqr::Input a) const;
    std::shared_ptr<const pinocchio::Model> _model;
    std::shared_ptr<const int> _identity;
    pinocchio::Data _data;
    Eigen::VectorXd _q, _input_q, _candidate_q, _v, _a;
    Counters _counters;
    // q-level: placements, frame placements, joint Jacobians. v-level (for
    // _v): velocity, velocity derivatives. a-level (for _a): acceleration and
    // full kinematics derivatives.
    bool _has_q = false, _positions = false, _frames = false,
         _jacobians = false, _has_v = false, _velocity = false,
         _acceleration = false, _velocity_derivatives = false,
         _derivatives = false;
};

/** Shared native frame evaluator infrastructure, independent of collision
 * geometry. */
class PinocchioFrameFunction : public ilqr::TangentFunction
{
  public:
    void setEvaluationContext(
        const std::shared_ptr<ilqr::EvaluationContext> &context) override;

  protected:
    PinocchioFrameFunction(
        std::shared_ptr<const pinocchio::Model> model,
        std::shared_ptr<const ilqr::StateSpace> configuration,
        std::shared_ptr<const ilqr::StateSpace> input_space,
        std::vector<std::string> frames, int output_size,
        std::shared_ptr<PinocchioModelWorkspace> workspace);
    void prepare(ilqr::Input q, bool derivatives);
    void frameJacobian(pinocchio::FrameIndex frame);
    std::shared_ptr<const pinocchio::Model> _model;
    std::shared_ptr<const ilqr::StateSpace> _configuration;
    std::shared_ptr<PinocchioModelWorkspace> _workspace_prototype, _workspace;
    std::vector<std::string> _names;
    std::vector<pinocchio::FrameIndex> _frames;
    ilqr::Matrix _frame_jacobian;
};

/** World frame origins in SoA order [all x; all y; all z]. */
class PinocchioFramePositions final : public PinocchioFrameFunction
{
  public:
    PinocchioFramePositions(
        std::shared_ptr<const pinocchio::Model> model,
        std::shared_ptr<const ilqr::StateSpace> configuration,
        std::vector<std::string> frames,
        std::shared_ptr<PinocchioModelWorkspace> workspace = {});
    std::unique_ptr<ilqr::Function> clone() const override;
    /** True when every joint integrates by a local exponential or
     * additively (revolute, prismatic, free-flyer, spherical, translation). */
    bool hasHessian() const override
    {
        return _exact_hessian;
    }

  private:
    void evaluateImpl(ilqr::Input q, ilqr::VectorOutput out) override;
    void tangentJacobian(ilqr::Input q, ilqr::MatrixOutput jac) override;
    bool _exact_hessian;
    /** Exact sum_i w_i d2 p_i / d delta2 for q (+) delta = integrate(q,
     * delta), from the WORLD joint Jacobians. */
    void tangentWeightedHessian(ilqr::Input q, ilqr::Input w,
                                ilqr::MatrixOutput hess) override;
    std::vector<Eigen::Vector3d> _omega, _point_jacobian;
};

/** World frame pose [xyz; quaternion xyzw]. */
class PinocchioFramePose final : public PinocchioFrameFunction
{
  public:
    PinocchioFramePose(std::shared_ptr<const pinocchio::Model> model,
                       std::shared_ptr<const ilqr::StateSpace> configuration,
                       std::string frame,
                       std::shared_ptr<PinocchioModelWorkspace> workspace = {});
    std::unique_ptr<ilqr::Function> clone() const override;

  private:
    void evaluateImpl(ilqr::Input q, ilqr::VectorOutput out) override;
    void tangentJacobian(ilqr::Input q, ilqr::MatrixOutput jac) override;
};

/** Input [q; target xyz; target quaternion xyzw], output
 * [world position error; log(R_target.transpose() * R_frame)].
 * Target quaternions are normalized internally; zero/nonfinite targets fail.
 * Analytical derivatives include all seven target coordinates.
 */
class PinocchioFramePoseError final : public PinocchioFrameFunction
{
  public:
    PinocchioFramePoseError(
        std::shared_ptr<const pinocchio::Model> model,
        std::shared_ptr<const ilqr::StateSpace> configuration,
        std::string frame,
        std::shared_ptr<PinocchioModelWorkspace> workspace = {});
    std::unique_ptr<ilqr::Function> clone() const override;
    /** The same joint condition as PinocchioFramePositions. */
    bool hasHessian() const override
    {
        return _exact_hessian;
    }

  private:
    void evaluateImpl(ilqr::Input z, ilqr::VectorOutput out) override;
    void tangentJacobian(ilqr::Input z, ilqr::MatrixOutput jac) override;
    /** Exact in the configuration chain: the position part as
     * PinocchioFramePositions; the orientation part composes the body
     * perturbation xi = Phi delta + 1/2 sum_{a<b} (phi_a x phi_b) delta_a
     * delta_b (product of exponentials, root to tip) with the analytical
     * curvature of log(R_target' R exp(xi)) in (xi, target quaternion),
     * series-evaluated at small rotation errors. */
    void tangentWeightedHessian(ilqr::Input z, ilqr::Input w,
                                ilqr::MatrixOutput hess) override;
    bool _exact_hessian;
    std::vector<Eigen::Vector3d> _omega, _point_jacobian;
    Eigen::Matrix3Xd _phi, _product;
    Eigen::MatrixXd _quadratic, _mixed;
};
} // namespace horizon::kinematics
#endif
