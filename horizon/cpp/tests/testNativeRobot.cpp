#include "horizon/pinocchio_robot.h"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <gtest/gtest.h>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>

using namespace horizon::ilqr;
using namespace horizon::kinematics;
namespace pin = pinocchio;
namespace
{
struct Robot
{
    std::shared_ptr<pin::Model> model = std::make_shared<pin::Model>();
    std::shared_ptr<PinocchioConfiguration> space;
    Vector q, v, a, tau;
    pin::FrameIndex tool, foot;
    Robot()
    {
        auto root = model->addJoint(0, pin::JointModelFreeFlyer(),
                                    pin::SE3::Identity(), "base");
        model->appendBodyToJoint(root,
                                 pin::Inertia(5., Eigen::Vector3d(.1, 0, .2),
                                              Eigen::Matrix3d::Identity()),
                                 pin::SE3::Identity());
        auto arm = model->addJoint(root, pin::JointModelRY(),
                                   pin::SE3::Identity(), "arm");
        model->appendBodyToJoint(arm,
                                 pin::Inertia(2., Eigen::Vector3d(.4, .1, .2),
                                              .3 * Eigen::Matrix3d::Identity()),
                                 pin::SE3::Identity());
        tool = model->addFrame(pin::Frame(
            "tool", arm, 0,
            pin::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(.6, 0, .1)),
            pin::OP_FRAME));
        foot =
            model->addFrame(pin::Frame("foot", root, 0,
                                       pin::SE3(Eigen::Matrix3d::Identity(),
                                                Eigen::Vector3d(.2, -.3, -.2)),
                                       pin::OP_FRAME));
        space = std::make_shared<PinocchioConfiguration>(model);
        q = pin::integrate(*model, pin::neutral(*model),
                           Vector::LinSpaced(model->nv, -.2, .3));
        v = Vector::LinSpaced(model->nv, -.3, .2);
        a = Vector::LinSpaced(model->nv, .2, -.1);
        tau = Vector::LinSpaced(model->nv, -1., 2.);
    }
};
void checkJacobian(TangentFunction &function, const Vector &input,
                   double tolerance = 2e-6)
{
    const auto &space = function.tangentInputSpace();
    Matrix jac(function.outputSize(), space.tangentSize()),
        numerical(jac.rows(), jac.cols());
    Vector value(function.outputSize());
    function.valueAndTangentLinearization(input, value, jac);
    Vector delta = Vector::Zero(space.tangentSize()), plus(input.size()),
           minus(input.size()), p(value.size()), m(value.size());
    for (int k = 0; k < space.tangentSize(); ++k)
    {
        delta[k] = 1e-6;
        space.integrate(input, delta, plus);
        delta[k] = -1e-6;
        space.integrate(input, delta, minus);
        delta[k] = 0;
        function.evaluate(plus, p);
        function.evaluate(minus, m);
        numerical.col(k) = (p - m) / 2e-6;
    }
    EXPECT_LT((jac - numerical).norm(), tolerance)
        << "shape " << jac.rows() << " x " << jac.cols();
}
Vector inputFor(Robot &robot, RobotQuantity quantity, Function &function)
{
    Vector input(function.inputSize());
    input.head(robot.model->nq) = robot.q;
    int remaining = input.size() - robot.model->nq;
    if (quantity == RobotQuantity::Difference)
    {
        input.tail(robot.model->nq) =
            pin::integrate(*robot.model, robot.q, .1 * robot.v);
        return input;
    }
    if (remaining >= robot.model->nv)
    {
        input.segment(robot.model->nq, robot.model->nv) = robot.v;
    }
    if (remaining >= 2 * robot.model->nv)
    {
        input.segment(robot.model->nq + robot.model->nv, robot.model->nv) =
            quantity == RobotQuantity::ForwardDynamics ? robot.tau : robot.a;
    }
    return input;
}
} // namespace

TEST(NativeRobot, AllAnalyticalQuantityJacobians)
{
    Robot robot;
    for (auto quantity :
         {RobotQuantity::QDot, RobotQuantity::Difference,
          RobotQuantity::FrameTransform, RobotQuantity::InverseDynamics,
          RobotQuantity::ForwardDynamics, RobotQuantity::MassMatrix,
          RobotQuantity::Gravity, RobotQuantity::NonlinearEffects,
          RobotQuantity::KineticEnergy, RobotQuantity::PotentialEnergy,
          RobotQuantity::CenterOfMass, RobotQuantity::ComPosition,
          RobotQuantity::ComVelocity, RobotQuantity::ComAcceleration,
          RobotQuantity::CentroidalMomentum, RobotQuantity::CentroidalDynamics,
          RobotQuantity::CentroidalMap})
    {
        SCOPED_TRACE(static_cast<int>(quantity));
        PinocchioRobotFunction function(robot.model, robot.space, quantity,
                                        "tool");
        checkJacobian(function, inputFor(robot, quantity, function));
    }
    for (auto reference : {pin::LOCAL, pin::WORLD, pin::LOCAL_WORLD_ALIGNED})
    {
        for (auto quantity :
             {RobotQuantity::FrameJacobian, RobotQuantity::FrameVelocity,
              RobotQuantity::FrameAcceleration,
              RobotQuantity::FrameSpatialAcceleration})
        {
            SCOPED_TRACE(std::to_string(static_cast<int>(quantity)) + " ref " +
                         std::to_string(reference));
            PinocchioRobotFunction function(robot.model, robot.space, quantity,
                                            "tool", reference);
            checkJacobian(function, inputFor(robot, quantity, function));
        }
    }
}

TEST(NativeRobot, DynamicsAndComValuesMatchIndependentPinocchio)
{
    Robot robot;
    pin::Data data(*robot.model);
    auto evaluate = [&](RobotQuantity quantity)
    {
        PinocchioRobotFunction f(robot.model, robot.space, quantity);
        Vector out(f.outputSize());
        f.evaluate(inputFor(robot, quantity, f), out);
        return out;
    };
    EXPECT_LT((evaluate(RobotQuantity::InverseDynamics) -
               pin::rnea(*robot.model, data, robot.q, robot.v, robot.a))
                  .norm(),
              1e-12);
    EXPECT_LT((evaluate(RobotQuantity::ForwardDynamics) -
               pin::aba(*robot.model, data, robot.q, robot.v, robot.tau))
                  .norm(),
              1e-12);
    Matrix M = pin::crba(*robot.model, data, robot.q);
    M.triangularView<Eigen::StrictlyLower>() =
        M.transpose().triangularView<Eigen::StrictlyLower>();
    EXPECT_LT((evaluate(RobotQuantity::MassMatrix) -
               Eigen::Map<const Vector>(M.data(), M.size()))
                  .norm(),
              1e-12);
    pin::centerOfMass(*robot.model, data, robot.q, robot.v, robot.a);
    Vector com(9);
    com << data.com[0], data.vcom[0], data.acom[0];
    EXPECT_LT((evaluate(RobotQuantity::CenterOfMass) - com).norm(), 1e-12);
    pin::computeCentroidalMomentumTimeVariation(*robot.model, data, robot.q,
                                                robot.v, robot.a);
    Vector centroidal(12);
    centroidal << data.hg.toVector(), data.dhg.toVector();
    EXPECT_LT((evaluate(RobotQuantity::CentroidalDynamics) - centroidal).norm(),
              1e-12);
    PinocchioRobotFunction symbolic_gravity(robot.model, robot.space,
                                            RobotQuantity::InverseDynamics, {},
                                            pin::LOCAL_WORLD_ALIGNED, true);
    Vector input(symbolic_gravity.inputSize());
    input << robot.q, robot.v, robot.a, Eigen::Vector3d(0, 0, -3.);
    checkJacobian(symbolic_gravity, input);
}

TEST(NativeRobot, ContactForwardInverseAndActuationJacobians)
{
    Robot robot;
    for (int dimension : {3, 6})
    {
        for (bool actuated : {false, true})
        {
            SCOPED_TRACE(std::to_string(dimension) + " actuated " +
                         std::to_string(actuated));
            Matrix S = Matrix::Identity(robot.model->nv, robot.model->nv);
            if (actuated)
            {
                S = S.rightCols(1).eval();
            }
            PinocchioContactDynamics function(robot.model, robot.space,
                                              {{"foot", dimension}}, S);
            Vector input(function.inputSize());
            input << robot.q, robot.v, Vector::LinSpaced(S.cols(), -.2, .3);
            Vector result(function.outputSize());
            function.evaluate(input, result);
            checkJacobian(function, input, 2e-5);
            pin::Data data(*robot.model);
            Matrix J = Matrix::Zero(6, robot.model->nv);
            pin::forwardKinematics(*robot.model, data, robot.q, robot.v,
                                   Vector::Zero(robot.model->nv));
            pin::computeJointJacobians(*robot.model, data);
            pin::updateFramePlacements(*robot.model, data);
            pin::getFrameJacobian(*robot.model, data, robot.foot,
                                  pin::LOCAL_WORLD_ALIGNED, J);
            Vector gamma =
                pin::getFrameClassicalAcceleration(
                    *robot.model, data, robot.foot, pin::LOCAL_WORLD_ALIGNED)
                    .toVector()
                    .head(dimension);
            EXPECT_LT(
                (J.topRows(dimension) * result.head(robot.model->nv) + gamma)
                    .norm(),
                1e-10);
            Vector required = pin::rnea(*robot.model, data, robot.q, robot.v,
                                        result.head(robot.model->nv));
            EXPECT_LT(
                (required - S * input.tail(S.cols()) -
                 J.topRows(dimension).transpose() * result.tail(dimension))
                    .norm(),
                1e-10);
            PinocchioContactDynamics inverse(robot.model, robot.space,
                                             {{"foot", dimension}}, Matrix(),
                                             true);
            Vector inverse_input(inverse.inputSize());
            inverse_input << robot.q, robot.v, result.head(robot.model->nv),
                result.tail(dimension);
            Vector torque(robot.model->nv);
            inverse.evaluate(inverse_input, torque);
            EXPECT_LT((torque - S * input.tail(S.cols())).norm(), 1e-10);
            checkJacobian(inverse, inverse_input, 2e-5);
        }
    }
}

TEST(NativeRobot, ContactActivationAndVelocityStabilization)
{
    Robot robot;
    const int nv = robot.model->nv;
    const Matrix S = Matrix::Identity(nv, nv).rightCols(nv - 1);
    const Vector tau = Vector::LinSpaced(S.cols(), -.2, .3);
    pin::Data data(*robot.model);
    pin::forwardKinematics(*robot.model, data, robot.q, robot.v,
                           Vector::Zero(nv));
    pin::computeJointJacobians(*robot.model, data);
    pin::updateFramePlacements(*robot.model, data);
    Matrix J = Matrix::Zero(6, nv);
    pin::getFrameJacobian(*robot.model, data, robot.foot,
                          pin::LOCAL_WORLD_ALIGNED, J);
    const Vector gamma =
        pin::getFrameClassicalAcceleration(*robot.model, data, robot.foot,
                                           pin::LOCAL_WORLD_ALIGNED)
            .toVector();
    for (int dimension : {3, 6})
    {
        for (double gain : {0., 7.})
        {
            SCOPED_TRACE(std::to_string(dimension) + " gain " +
                         std::to_string(gain));
            ContactDynamicsOptions options;
            options.activation = true;
            options.velocity_gain = gain;
            PinocchioContactDynamics function(robot.model, robot.space,
                                              {{"foot", dimension}}, S, false,
                                              {}, options);
            ASSERT_EQ(function.inputSize(),
                      robot.model->nq + nv + S.cols() + 1);
            Vector input(function.inputSize()),
                result(function.outputSize());
            for (double m : {1., 0., .4})
            {
                SCOPED_TRACE("activation " + std::to_string(m));
                input << robot.q, robot.v, tau, m;
                function.evaluate(input, result);
                checkJacobian(function, input, 2e-5);
                const Vector a = result.head(nv), f = result.tail(dimension);
                const Matrix Jc = J.topRows(dimension);
                Vector required = pin::rnea(*robot.model, data, robot.q,
                                            robot.v, a);
                EXPECT_LT((required - S * tau - m * Jc.transpose() * f).norm(),
                          1e-10);
                EXPECT_LT((m * (Jc * a + gamma.head(dimension) +
                                gain * Jc * robot.v) -
                           (m - 1) * f)
                              .norm(),
                          1e-10);
            }
            // Detached contacts reduce to unconstrained forward dynamics.
            input << robot.q, robot.v, tau, 0.;
            function.evaluate(input, result);
            EXPECT_LT((result.head(nv) -
                       pin::aba(*robot.model, data, robot.q, robot.v, S * tau))
                          .norm(),
                      1e-10);
            EXPECT_EQ(result.tail(dimension).norm(), 0.);
        }
    }
    // Without activation inputs the gain changes only the contact rows.
    ContactDynamicsOptions stabilized;
    stabilized.velocity_gain = 3.;
    PinocchioContactDynamics function(robot.model, robot.space, {{"foot", 3}},
                                      S, false, {}, stabilized);
    Vector input(function.inputSize()), result(function.outputSize());
    input << robot.q, robot.v, tau;
    function.evaluate(input, result);
    checkJacobian(function, input, 2e-5);
    EXPECT_LT((J.topRows(3) * result.head(nv) + gamma.head(3) +
               3. * J.topRows(3) * robot.v)
                  .norm(),
              1e-10);
    ContactDynamicsOptions negative;
    negative.velocity_gain = -1.;
    EXPECT_THROW(PinocchioContactDynamics(robot.model, robot.space,
                                          {{"foot", 3}}, S, false, {},
                                          negative),
                 std::invalid_argument);
    EXPECT_THROW(PinocchioContactDynamics(robot.model, robot.space,
                                          {{"foot", 3}}, Matrix(), true, {},
                                          stabilized),
                 std::invalid_argument);
}

TEST(NativeRobot, EmptyContactsAndInvalidSets)
{
    Robot robot;
    PinocchioContactDynamics free(robot.model, robot.space, {});
    Vector input(free.inputSize());
    input << robot.q, robot.v, robot.tau;
    Vector result(free.outputSize());
    free.evaluate(input, result);
    pin::Data data(*robot.model);
    EXPECT_LT(
        (result - pin::aba(*robot.model, data, robot.q, robot.v, robot.tau))
            .norm(),
        1e-10);
    EXPECT_THROW(
        PinocchioContactDynamics(robot.model, robot.space, {{"missing", 3}}),
        std::invalid_argument);
    EXPECT_THROW(
        PinocchioContactDynamics(robot.model, robot.space, {{"foot", 4}}),
        std::invalid_argument);
    EXPECT_THROW(PinocchioContactDynamics(robot.model, robot.space,
                                          {{"foot", 3}, {"foot", 6}}),
                 std::invalid_argument);
    EXPECT_THROW(PinocchioContactDynamics(nullptr, robot.space, {}),
                 std::invalid_argument);
    PinocchioContactDynamics singular(robot.model, robot.space,
                                      {{"foot", 6}, {"tool", 6}});
    Vector output(singular.outputSize());
    EXPECT_THROW(singular.evaluate(input, output), EvaluationError);
}

TEST(NativeRobot, QdotCompositePlanarContinuousAndSphericalJoints)
{
    auto model = std::make_shared<pin::Model>();
    pin::JointModelComposite composite;
    composite.addJoint(pin::JointModelFreeFlyer());
    composite.addJoint(pin::JointModelRY());
    auto root = model->addJoint(0, composite, pin::SE3::Identity(), "root");
    auto planar = model->addJoint(root, pin::JointModelPlanar(),
                                  pin::SE3::Identity(), "planar");
    auto continuous = model->addJoint(planar, pin::JointModelRUBZ(),
                                      pin::SE3::Identity(), "continuous");
    model->addJoint(continuous, pin::JointModelSpherical(),
                    pin::SE3::Identity(), "spherical");
    auto space = std::make_shared<PinocchioConfiguration>(model);
    Vector q = pin::integrate(*model, pin::neutral(*model),
                              Vector::LinSpaced(model->nv, -.2, .3));
    Vector v = Vector::LinSpaced(model->nv, .1, -.4),
           input(q.size() + v.size());
    input << q, v;
    PinocchioRobotFunction function(model, space, RobotQuantity::QDot);
    checkJacobian(function, input);
    Vector value(q.size());
    function.evaluate(input, value);
    Vector expected = (pin::integrate(*model, q, (1e-7 * v).eval()) -
                       pin::integrate(*model, q, (-1e-7 * v).eval())) /
        (2e-7);
    EXPECT_LT((value - expected).norm(), 1e-8);
}

TEST(NativeRobot, CombinedDynamicsRemoveRedundantNominalAlgorithms)
{
    Robot robot;
    PinocchioRobotFunction aba(robot.model, robot.space,
                               RobotQuantity::ForwardDynamics);
    Vector input = inputFor(robot, RobotQuantity::ForwardDynamics, aba);
    Vector value(aba.outputSize()), independent(value.size());
    Matrix jac(value.size(), aba.tangentInputSpace().tangentSize());
    for (int i = 0; i < 3; ++i)
    {
        input.tail(robot.model->nv).array() += .13;
        auto before = aba.dynamicsCounters();
        aba.valueAndTangentLinearization(input, value, jac);
        EXPECT_EQ(aba.dynamicsCounters().aba_values, before.aba_values);
        EXPECT_EQ(aba.dynamicsCounters().aba_derivatives,
                  before.aba_derivatives + 1);
        pin::Data data(*robot.model);
        independent = pin::aba(*robot.model, data, input.head(robot.model->nq),
                               input.segment(robot.model->nq, robot.model->nv),
                               input.tail(robot.model->nv));
        EXPECT_LT((value - independent).norm(), 1e-12);
        aba.evaluate(input, independent);
        EXPECT_EQ(aba.dynamicsCounters().aba_values, before.aba_values + 1);
        EXPECT_EQ(aba.dynamicsCounters().aba_derivatives,
                  before.aba_derivatives + 1);
    }
    for (auto contacts :
         {std::vector<ContactSpec>{}, std::vector<ContactSpec>{{"foot", 3}},
          std::vector<ContactSpec>{{"foot", 6}}})
    {
        PinocchioContactDynamics contact(robot.model, robot.space, contacts);
        Vector z(contact.inputSize());
        z << robot.q, robot.v, robot.tau;
        Vector combined(contact.outputSize()), separate(combined.size());
        Matrix J(combined.size(), contact.tangentInputSpace().tangentSize());
        for (int i = 0; i < 3; ++i)
        {
            z.tail(robot.model->nv).array() += .17;
            auto before = contact.dynamicsCounters();
            contact.valueAndTangentLinearization(z, combined, J);
            EXPECT_EQ(contact.dynamicsCounters().contact_kkt_factorizations,
                      before.contact_kkt_factorizations + 1);
            contact.evaluate(z, separate);
            EXPECT_LT((combined - separate).norm(), 1e-12);
            EXPECT_EQ(contact.dynamicsCounters().contact_kkt_factorizations,
                      before.contact_kkt_factorizations + 2);
        }
        checkJacobian(contact, z, 2e-5);
    }
}

TEST(NativeRobot, AnalyticalDefectTransportMatchesCertifiedDenseSolve)
{
    Robot robot;
    auto velocities = std::make_shared<EuclideanSpace>(robot.model->nv);
    ProductSpace space({robot.space, velocities});
    const int nt = space.tangentSize();
    Vector stored(space.stateSize()), predicted(stored.size());
    stored << robot.q, robot.v;
    for (double scale : {0., .3, 1.5, 3.})
    {
        Vector delta = scale * Vector::LinSpaced(nt, -.35, .4);
        if (scale == 3.)
        {
            delta.segment<3>(3) =
                delta.segment<3>(3).normalized() * (std::acos(-1.) - 1e-7);
        }
        space.integrate(stored, delta, predicted);
        for (bool negative : {false, true})
        {
            if (negative)
            {
                predicted.segment<4>(3) *= -1;
            }
            Vector gap(nt), defect(nt);
            Matrix from(nt, nt), to(nt, nt), transport(nt, nt);
            space.linearizeDefect(stored, predicted, gap, from, to, transport,
                                  defect);
            Matrix dense = -from.fullPivLu().solve(to);
            EXPECT_LT((transport - dense).norm(), 2e-12);
            EXPECT_LT((defect + from.fullPivLu().solve(gap)).norm(), 2e-12);
            Matrix A = Matrix::Random(nt, nt), B = Matrix::Random(nt, 4);
            Matrix expectedA = dense * A, expectedB = dense * B;
            space.applyDefectTransport(stored, predicted, gap, transport, A, B);
            EXPECT_LT((A - expectedA).norm(), 3e-12);
            EXPECT_LT((B - expectedB).norm(), 3e-12);
        }
    }
}

TEST(NativeRobot, OffManifoldStorageRetainsGenericTransportApplication)
{
    Robot robot;
    Vector stored = robot.q, predicted = robot.q,
           gap = Vector::Zero(robot.model->nv);
    stored.segment<4>(3) *= 1.2;
    Matrix transport = Matrix::Random(robot.model->nv, robot.model->nv);
    EXPECT_FALSE(
        robot.space->defectTransport(stored, predicted, gap, transport));
    Matrix A = Matrix::Random(robot.model->nv, 5),
           B = Matrix::Random(robot.model->nv, 2);
    Matrix expectedA = transport * A, expectedB = transport * B;
    robot.space->applyDefectTransport(stored, predicted, gap, transport, A, B);
    EXPECT_LT((A - expectedA).norm(), 1e-14);
    EXPECT_LT((B - expectedB).norm(), 1e-14);
}

TEST(NativeRobot, VectorSpaceJointsHaveIdentityCoordinates)
{
    Robot robot; // free flyer (nq 7, nv 6) + revolute arm
    std::vector<int> identity;
    robot.space->identityCoordinates(identity);
    std::vector<int> expected(robot.model->nq, -1);
    expected[7] = 6;
    EXPECT_EQ(identity, expected);
    ProductSpace state({robot.space,
                        std::make_shared<EuclideanSpace>(robot.model->nv)});
    state.identityCoordinates(identity);
    ASSERT_EQ(int(identity.size()), robot.model->nq + robot.model->nv);
    EXPECT_EQ(identity[7], 6);
    for (int i = 0; i < robot.model->nv; ++i)
    {
        EXPECT_EQ(identity[robot.model->nq + i], robot.model->nv + i);
    }
    // The identity claim is exact: integrate adds on those coordinates.
    Vector dv = Vector::LinSpaced(robot.model->nv, -.8, 1.3), out(robot.q.size());
    robot.space->integrate(robot.q, dv, out);
    EXPECT_DOUBLE_EQ(out[7], robot.q[7] + dv[6]);
}

TEST(NativeRobot, JointBlockRetractionHessianMatchesGenericDifferences)
{
    // Forwards everything except retractionHessian, which stays generic.
    struct Generic final : StateSpace
    {
        std::shared_ptr<PinocchioConfiguration> space;
        int stateSize() const override { return space->stateSize(); }
        int tangentSize() const override { return space->tangentSize(); }
        void neutral(VectorOutput x) const override { space->neutral(x); }
        void integrate(Input x, Input dx, VectorOutput out) const override
        {
            space->integrate(x, dx, out);
        }
        void difference(Input a, Input b, VectorOutput out) const override
        {
            space->difference(a, b, out);
        }
    };
    auto model = std::make_shared<pin::Model>();
    pin::JointModelComposite composite;
    composite.addJoint(pin::JointModelFreeFlyer());
    composite.addJoint(pin::JointModelRY());
    auto root = model->addJoint(0, composite, pin::SE3::Identity(), "root");
    auto planar = model->addJoint(root, pin::JointModelPlanar(),
                                  pin::SE3::Identity(), "planar");
    auto revolute = model->addJoint(planar, pin::JointModelRX(),
                                    pin::SE3::Identity(), "revolute");
    auto continuous = model->addJoint(revolute, pin::JointModelRUBZ(),
                                      pin::SE3::Identity(), "continuous");
    model->addJoint(continuous, pin::JointModelSpherical(),
                    pin::SE3::Identity(), "spherical");
    Generic generic;
    generic.space = std::make_shared<PinocchioConfiguration>(model);
    const Vector q = pin::integrate(*model, pin::neutral(*model),
                                    Vector::LinSpaced(model->nv, -.2, .3));
    const Vector w = Vector::LinSpaced(model->nq, 1.5, -.7);
    Matrix expected(model->nv, model->nv), actual(model->nv, model->nv);
    generic.retractionHessian(q, w, expected);
    generic.space->retractionHessian(q, w, actual);
    EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(), 1e-6);

    // Weights on vector-space coordinates only: exactly zero curvature.
    Vector linear = Vector::Zero(model->nq);
    const auto &joint = model->joints[revolute];
    linear[joint.idx_q()] = 3.;
    actual.setConstant(1.);
    generic.space->retractionHessian(q, linear, actual);
    EXPECT_TRUE(actual.isZero(0));
}
