#ifndef HORIZON_PINOCCHIO_ROBOT_H
#define HORIZON_PINOCCHIO_ROBOT_H

#include "horizon/pinocchio_kinematics.h"

namespace horizon::kinematics
{
/** Native robot computations. Matrix outputs are flattened column-major;
 * spatial vectors are [linear; angular]. Every Jacobian is analytical. */
enum class RobotQuantity
{
    QDot,
    Difference,
    FrameJacobian,
    FrameVelocity,
    FrameAcceleration,
    FrameSpatialAcceleration,
    FrameTransform,
    InverseDynamics,
    ForwardDynamics,
    MassMatrix,
    Gravity,
    NonlinearEffects,
    KineticEnergy,
    PotentialEnergy,
    CenterOfMass,
    ComPosition,
    ComVelocity,
    ComAcceleration,
    CentroidalMomentum,
    CentroidalDynamics,
    CentroidalMap
};

/** Algorithm work counts, independent of optional timing instrumentation. */
struct NativeDynamicsCounters
{
    std::size_t aba_values = 0, aba_derivatives = 0,
                contact_kkt_factorizations = 0;
};

class PinocchioRobotFunction final : public ilqr::TangentFunction
{
  public:
    PinocchioRobotFunction(
        std::shared_ptr<const pinocchio::Model> model,
        std::shared_ptr<const PinocchioConfiguration> configuration,
        RobotQuantity quantity, std::string frame = {},
        pinocchio::ReferenceFrame reference = pinocchio::LOCAL_WORLD_ALIGNED,
        bool symbolic_gravity = false,
        std::shared_ptr<PinocchioModelWorkspace> workspace = {});
    ~PinocchioRobotFunction() override;
    const NativeDynamicsCounters &dynamicsCounters() const;
    std::unique_ptr<ilqr::Function> clone() const override;
    void setEvaluationContext(
        const std::shared_ptr<ilqr::EvaluationContext> &context) override;

  private:
    bool expectsFusedTangentEvaluation() const override;
    void evaluateImpl(ilqr::Input z, ilqr::VectorOutput out) override;
    void tangentJacobian(ilqr::Input z, ilqr::MatrixOutput jac) override;
    void valueAndTangentJacobian(ilqr::Input z, ilqr::VectorOutput value,
                                 ilqr::MatrixOutput jac) override;
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

/** Fixed bilateral contact at a named frame origin. Dimension 3 constrains
 * classical linear acceleration; dimension 6 additionally constrains angular
 * acceleration. Forces/wrenches are world-aligned, at the contact origin. */
struct ContactSpec
{
    std::string frame;
    int dimension = 3;
    ContactSpec() = default;
    ContactSpec(std::string frame, int dimension = 3)
        : frame(std::move(frame)), dimension(dimension)
    {
    }
};

/** Forward-mode options.
 *
 * activation appends one input m_i per contact; the forward system becomes
 * M vdot + h = S tau + J.transpose() D f, D (J vdot + gamma + kv J v) =
 * (D - I) f, with D = diag(m). m_i = 1 is a rigid contact, m_i = 0 gives
 * f_i = 0 and removes it from the dynamics, so one evaluator serves every
 * contact phase. Intermediate values blend smoothly and are differentiated
 * exactly.
 *
 * velocity_gain (kv >= 0) adds Baumgarte velocity stabilization: contact
 * velocity decays at rate kv instead of being preserved. With explicit
 * steps of length dt, kv = 1 / dt removes the contact velocity in one step,
 * which also absorbs touchdown impacts.
 */
struct ContactDynamicsOptions
{
    bool activation = false;
    double velocity_gain = 0.;
};

/** Forward input [q; v; tau] (plus [m] with activation), output [vdot; f].
 * Inverse input [q; v; vdot; f], output generalized tau. Forward uses
 * M vdot + h = S tau + J.transpose() f, J vdot + gamma = 0 (see
 * ContactDynamicsOptions for activation and stabilization). The contact set
 * is fixed for the evaluator lifetime. Requires independent active contact
 * rows; singular sets fail explicitly. All derivatives are analytical
 * implicit KKT derivatives.
 */
class PinocchioContactDynamics final : public ilqr::TangentFunction
{
  public:
    PinocchioContactDynamics(
        std::shared_ptr<const pinocchio::Model> model,
        std::shared_ptr<const PinocchioConfiguration> configuration,
        std::vector<ContactSpec> contacts, ilqr::Matrix actuation = {},
        bool inverse = false,
        std::shared_ptr<PinocchioModelWorkspace> workspace = {},
        ContactDynamicsOptions options = {});
    ~PinocchioContactDynamics() override;
    const NativeDynamicsCounters &dynamicsCounters() const;
    std::unique_ptr<ilqr::Function> clone() const override;
    void setEvaluationContext(
        const std::shared_ptr<ilqr::EvaluationContext> &context) override;

  private:
    void evaluateImpl(ilqr::Input z, ilqr::VectorOutput out) override;
    void tangentJacobian(ilqr::Input z, ilqr::MatrixOutput jac) override;
    void valueAndTangentJacobian(ilqr::Input z, ilqr::VectorOutput value,
                                 ilqr::MatrixOutput jac) override;
    void linearizeFromNominal(ilqr::Input z, ilqr::MatrixOutput jac);
    struct Impl;
    std::unique_ptr<Impl> _impl;
};
} // namespace horizon::kinematics
#endif
