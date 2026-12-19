#include "horizon/pinocchio_kinematics.h"
#include "horizon/pinocchio_robot.h"
#include "ilqr/casadi_function.h"
#include "ilqr/ilqr_impl.h"
#include <Eigen/Geometry>
#include <chrono>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iostream>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/spatial/explog.hpp>

using namespace horizon::ilqr;
using namespace horizon::kinematics;
namespace pin = pinocchio;

namespace horizon
{
struct IterativeLQRTestAccess
{
    using Dynamics = IterativeLQR::Dynamics;
    using FunctionWorkspace = IterativeLQR::FunctionWorkspace;
};
} // namespace horizon

namespace
{
struct Robot
{
    std::shared_ptr<pin::Model> model = std::make_shared<pin::Model>();
    std::shared_ptr<PinocchioConfiguration> space;
    Vector q;
    pin::FrameIndex tool, contact;
    Robot()
    {
        auto base = model->addJoint(0, pin::JointModelFreeFlyer(),
                                    pin::SE3::Identity(), "base");
        auto arm = model->addJoint(base, pin::JointModelRY(),
                                   pin::SE3::Identity(), "arm");
        tool = model->addFrame(
            pin::Frame("tool", arm, 0,
                       pin::SE3(Eigen::AngleAxisd(.3, Eigen::Vector3d::UnitX())
                                    .toRotationMatrix(),
                                Eigen::Vector3d(.7, -.1, .2)),
                       pin::OP_FRAME));
        contact =
            model->addFrame(pin::Frame("contact", base, 0,
                                       pin::SE3(Eigen::Matrix3d::Identity(),
                                                Eigen::Vector3d(-.3, .2, -.4)),
                                       pin::OP_FRAME));
        space = std::make_shared<PinocchioConfiguration>(model);
        q = pin::integrate(*model, pin::neutral(*model),
                           Vector::LinSpaced(model->nv, -.2, .3));
    }
};

Matrix numericalTangent(TangentFunction &function, const Vector &z,
                        double eps = 1e-7)
{
    const auto &space = function.tangentInputSpace();
    Matrix jac(function.outputSize(), space.tangentSize());
    Vector delta = Vector::Zero(space.tangentSize()), plus(z.size()),
           minus(z.size());
    Vector a(function.outputSize()), b(function.outputSize());
    for (int i = 0; i < delta.size(); ++i)
    {
        delta[i] = eps;
        space.integrate(z, delta, plus);
        delta[i] = -eps;
        space.integrate(z, delta, minus);
        delta[i] = 0;
        function.evaluate(plus, a);
        function.evaluate(minus, b);
        jac.col(i) = (a - b) / (2 * eps);
    }
    return jac;
}
} // namespace

TEST(FrameKinematics, TangentOutputStepAndInfeasibleDefectTransport)
{
    Robot robot;
    const int nq = robot.model->nq, nv = robot.model->nv;
    auto step = std::make_shared<PinocchioStep>(robot.space, .13);
    Vector z(nq + nv), prediction(nq), plus(nq + nv), minus(nq + nv), yp(nq),
        ym(nq), dp(nv), dm(nv);
    z << robot.q, Vector::LinSpaced(nv, -.4, .3);
    Matrix local(nv, 2 * nv), numeric(nv, 2 * nv);
    step->valueAndTangentOutputLinearization(z, prediction, local);
    for (int i = 0; i < 2 * nv; ++i)
    {
        Vector direction = Vector::Zero(2 * nv);
        direction(i) = 1e-7;
        step->tangentInputSpace().integrate(z, direction, plus);
        step->tangentInputSpace().integrate(z, -direction, minus);
        step->evaluate(plus, yp);
        step->evaluate(minus, ym);
        robot.space->difference(prediction, yp, dp);
        robot.space->difference(prediction, ym, dm);
        numeric.col(i) = (dp - dm) / 2e-7;
    }
    EXPECT_LT((local - numeric).norm(), 1e-7);

    using Access = horizon::IterativeLQRTestAccess;
    FunctionSpec spec{step, {}};
    Access::Dynamics direct(nq, nv), fallback(nq, nv);
    direct.space = robot.space;
    fallback.space = std::make_shared<PinocchioConfiguration>(robot.model);
    direct.native = std::make_shared<Access::FunctionWorkspace>(spec, nq, nv);
    fallback.native = std::make_shared<Access::FunctionWorkspace>(spec, nq, nv);
    for (double offset : {0., .3, -1.2})
    {
        Vector next(nq), delta = Vector::Constant(nv, offset);
        robot.space->integrate(prediction, delta, next);
        for (double sign : {1., -1.})
        {
            next.segment<4>(3) *= sign;
            direct.linearize(z.head(nq), z.tail(nv), next, 0);
            fallback.linearize(z.head(nq), z.tail(nv), next, 0);
            EXPECT_LT((direct.A() - fallback.A()).norm(), 1e-10);
            EXPECT_LT((direct.B() - fallback.B()).norm(), 1e-10);
            EXPECT_LT((direct.d - fallback.d).norm(), 1e-10);
            Vector gap(nv), defect(nv);
            Matrix A(nv, nv), B(nv, nv), transport(nv, nv);
            robot.space->linearizeDefect(next, prediction, gap, A, B, transport,
                                         defect);
            Eigen::FullPivLU<Matrix> dense(A);
            ASSERT_TRUE(dense.isInvertible());
            EXPECT_LT((transport + dense.solve(B)).norm(), 1e-10);
            EXPECT_LT((defect + dense.solve(gap)).norm(), 1e-10);
            next.segment<4>(3) *= sign;
        }
    }
    Matrix wrong = Matrix::Zero(nv, nv);
    EXPECT_THROW(step->valueAndTangentOutputLinearization(z, prediction, wrong),
                 std::invalid_argument);
}

TEST(FrameKinematics, GraphDynamicsUsesStepTangentOutput)
{
    Robot robot;
    const int nq = robot.model->nq, nv = robot.model->nv, nx = nq + nv;
    const double dt = .1;
    auto velocity = std::make_shared<EuclideanSpace>(nv);
    auto state = std::make_shared<ProductSpace>(
        std::vector<std::shared_ptr<const StateSpace>>{robot.space, velocity});
    auto other = std::make_shared<ProductSpace>(
        std::vector<std::shared_ptr<const StateSpace>>{
            std::make_shared<PinocchioConfiguration>(robot.model), velocity});
    SymbolicFunctionManager manager;
    auto step =
        manager.addNative("step", std::make_shared<PinocchioStep>(robot.space, 1.));
    auto x = casadi::MX::sym("x", nx), u = casadi::MX::sym("u", nv);
    auto q = x(casadi::Slice(0, nq)), v = x(casadi::Slice(nq, nx));
    auto next = step(casadi::MX::vertcat({q, dt * v + .5 * dt * dt * u}));
    manager.addExpression("selected", {x, u},
                          casadi::MX::vertcat({next, v + dt * u}), false);
    // The prediction is also read by a Euclidean row: ambient route.
    manager.addExpression(
        "reused", {x, u},
        casadi::MX::vertcat({next, v + dt * u + next(0) * next(1)}), false);

    Vector x0(nx), u0 = Vector::LinSpaced(nv, -.5, .4), z(nx + nv);
    x0 << robot.q, Vector::LinSpaced(nv, .3, -.2);
    z << x0, u0;
    using Access = horizon::IterativeLQRTestAccess;
    for (const auto *name : {"selected", "reused"})
    {
        const auto &spec = manager.at(name);
        auto probe = spec.function->clone();
        auto *graph = dynamic_cast<StageTangentLinearization *>(probe.get());
        ASSERT_NE(graph, nullptr);
        EXPECT_EQ(graph->hasStageTangentOutput(*state, nv),
                  std::string(name) == "selected");
        EXPECT_FALSE(graph->hasStageTangentOutput(*other, nv));

        Access::Dynamics direct(nx, nv), fallback(nx, nv);
        direct.space = state;
        fallback.space = other;
        direct.native = std::make_shared<Access::FunctionWorkspace>(spec, nx, nv);
        fallback.native =
            std::make_shared<Access::FunctionWorkspace>(spec, nx, nv);
        Vector prediction(nx);
        spec.function->clone()->evaluate(z, prediction);
        for (double offset : {0., .3, -1.2})
        {
            Vector xnext(nx);
            state->integrate(prediction, Vector::Constant(2 * nv, offset),
                             xnext);
            direct.linearize(x0, u0, xnext, 0);
            fallback.linearize(x0, u0, xnext, 0);
            EXPECT_LT((direct.A() - fallback.A()).norm(), 1e-9) << name;
            EXPECT_LT((direct.B() - fallback.B()).norm(), 1e-9) << name;
            EXPECT_LT((direct.d - fallback.d).norm(), 1e-10) << name;
        }
    }
}

TEST(FrameKinematics, DISABLED_ProfileTangentOutputDefectLinearization)
{
    Robot robot;
    const int nq = robot.model->nq, nv = robot.model->nv;
    auto step = std::make_shared<PinocchioStep>(robot.space, .13);
    FunctionSpec spec{step, {}};
    using Access = horizon::IterativeLQRTestAccess;
    Access::Dynamics direct(nq, nv), fallback(nq, nv);
    direct.space = robot.space;
    fallback.space = std::make_shared<PinocchioConfiguration>(robot.model);
    direct.native = std::make_shared<Access::FunctionWorkspace>(spec, nq, nv);
    fallback.native = std::make_shared<Access::FunctionWorkspace>(spec, nq, nv);
    Vector u = Vector::LinSpaced(nv, -.4, .3), next(nq);
    robot.space->integrate(robot.q, Vector::Constant(nv, .2), next);
    double checksum = 0;
    auto run = [&](Access::Dynamics &d)
    {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 10000; ++i)
        {
            d.linearize(robot.q, u, next, 0);
            checksum += d.A()(0, 0);
        }
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - start)
                   .count() /
            10000;
    };
    if (const char *mode = std::getenv("HORIZON_BENCH_DYNAMICS_PATH"))
    {
        const std::string path(mode);
        ASSERT_TRUE(path == "direct" || path == "fallback");
        const double elapsed = run(path == "direct" ? direct : fallback);
        std::cout << path
                  << " tangent defect linearization us/call: " << elapsed
                  << '\n';
        EXPECT_TRUE(std::isfinite(checksum));
        return;
    }
    run(direct);
    run(fallback);
    for (int i = 0; i < 3; ++i)
    {
        const double a = run(direct), b = run(fallback);
        std::cout << "tangent defect linearization us/call: direct=" << a
                  << " fallback=" << b << '\n';
    }
    EXPECT_TRUE(std::isfinite(checksum));
}

TEST(FrameKinematics, DISABLED_ProfileStructuredDefectTransport)
{
    for (int joints : {1, 12, 30})
    {
        auto model = std::make_shared<pin::Model>();
        auto base = model->addJoint(0, pin::JointModelFreeFlyer(),
                                    pin::SE3::Identity(), "base");
        for (int i = 0; i < joints; ++i)
        {
            model->addJoint(base, pin::JointModelRY(), pin::SE3::Identity(),
                            "joint" + std::to_string(i));
        }
        PinocchioConfiguration space(model);
        const int nt = space.tangentSize();
        Vector from(space.stateSize()), to(space.stateSize()), gap(nt),
            defect(nt), delta = Vector::LinSpaced(nt, -.2, .3);
        space.neutral(from);
        space.integrate(from, delta, to);
        Matrix A(nt, nt), B(nt, nt), transport(nt, nt);
        double checksum = 0;
        auto run = [&](bool structured)
        {
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 10000; ++i)
            {
                if (structured)
                {
                    space.linearizeDefect(from, to, gap, A, B, transport,
                                          defect);
                }
                else
                {
                    space.difference(from, to, gap);
                    space.differenceJacobians(from, to, A, B);
                    Eigen::FullPivLU<Matrix> lu(A);
                    transport = -lu.solve(B);
                    defect = -lu.solve(gap);
                }
                checksum += transport(0, 0) + defect(0);
            }
            return std::chrono::duration<double, std::micro>(
                       std::chrono::steady_clock::now() - start)
                       .count() /
                10000;
        };
        run(true);
        run(false);
        for (int i = 0; i < 3; ++i)
        {
            const double structured = run(true), dense = run(false);
            std::cout << "defect transport nv=" << nt
                      << " us/call: structured=" << structured
                      << " dense=" << dense << '\n';
        }
        EXPECT_TRUE(std::isfinite(checksum));
    }
}

TEST(FrameKinematics, PositionsAndPoseMatchIndependentPinocchioAndDerivatives)
{
    Robot robot;
    pin::Data reference(*robot.model);
    pin::forwardKinematics(*robot.model, reference, robot.q);
    pin::updateFramePlacements(*robot.model, reference);
    PinocchioFramePositions positions(robot.model, robot.space,
                                      {"contact", "tool"});
    Vector value(6);
    Matrix jac(6, robot.model->nv);
    positions.valueAndTangentLinearization(robot.q, value, jac);
    for (int i = 0; i < 2; ++i)
    {
        const auto &p =
            reference.oMf[i == 0 ? robot.contact : robot.tool].translation();
        EXPECT_NEAR(value[i], p.x(), 1e-13);
        EXPECT_NEAR(value[2 + i], p.y(), 1e-13);
        EXPECT_NEAR(value[4 + i], p.z(), 1e-13);
    }
    EXPECT_LT((jac - numericalTangent(positions, robot.q)).norm(), 2e-8);
    PinocchioFramePose pose(robot.model, robot.space, "tool");
    Vector actual(7);
    Matrix pose_jac(7, robot.model->nv);
    pose.valueAndTangentLinearization(robot.q, actual, pose_jac);
    EXPECT_LT(
        (actual.head<3>() - reference.oMf[robot.tool].translation()).norm(),
        1e-13);
    Eigen::Quaterniond orientation;
    orientation.coeffs() = actual.tail<4>();
    EXPECT_LT(
        (orientation.toRotationMatrix() - reference.oMf[robot.tool].rotation())
            .norm(),
        1e-13);
    EXPECT_LT((pose_jac - numericalTangent(pose, robot.q)).norm(), 2e-8);
}

TEST(FrameKinematics, PositionsWeightedTangentHessianMatchesFiniteDifferences)
{
    Robot robot;
    PinocchioFramePositions positions(robot.model, robot.space,
                                      {"contact", "tool"});
    ASSERT_TRUE(positions.hasHessian());
    const int nv = robot.model->nv;
    const Vector w = Vector::LinSpaced(6, -.7, 1.1);
    Matrix hess(nv, nv), numerical(nv, nv);
    positions.weightedTangentHessian(robot.q, w, hess);
    // second differences of w' p(integrate(q, delta))
    const double h = 1e-4;
    Vector delta(nv), y(robot.q.size()), value(6);
    auto f = [&](int i, double si, int j, double sj)
    {
        delta.setZero();
        if (i >= 0)
            delta[i] += si * h;
        if (j >= 0)
            delta[j] += sj * h;
        robot.space->integrate(robot.q, delta, y);
        positions.evaluate(y, value);
        return w.dot(value);
    };
    const double f0 = f(-1, 0, -1, 0);
    for (int i = 0; i < nv; ++i)
    {
        numerical(i, i) = (f(i, 1, -1, 0) - 2 * f0 + f(i, -1, -1, 0)) / (h * h);
        for (int j = 0; j < i; ++j)
        {
            numerical(i, j) = numerical(j, i) =
                (f(i, 1, j, 1) - f(i, 1, j, -1) - f(i, -1, j, 1) +
                 f(i, -1, j, -1)) /
                (4 * h * h);
        }
    }
    EXPECT_LT((hess - numerical).norm(), 1e-6 * (1 + numerical.norm()));
    EXPECT_GT(hess.norm(), .1);
}

TEST(FrameKinematics, PoseErrorWeightedTangentHessianMatchesFiniteDifferences)
{
    Robot robot;
    PinocchioFramePose pose(robot.model, robot.space, "tool");
    PinocchioFramePoseError error(robot.model, robot.space, "tool");
    ASSERT_TRUE(error.hasHessian());
    const int nt = robot.model->nv + 7;
    Vector target(7);
    pose.evaluate(robot.q, target);
    const Eigen::Quaterniond actual(target[6], target[3], target[4], target[5]);
    // the series branch of the log curvature is below .2 rad
    for (double angle : {0., 1e-3, .19, .21, .7, 2.5, 3.})
    {
        Vector z(robot.model->nq + 7);
        z << robot.q, target;
        const Eigen::Quaterniond desired = actual *
            Eigen::Quaterniond(
                Eigen::AngleAxisd(angle, Eigen::Vector3d(1, -2, 3).normalized()));
        z.tail<4>() = 1.3 * desired.coeffs();
        z.segment<3>(robot.model->nq) += Eigen::Vector3d(.02, -.03, .01);
        for (const Vector &w :
             {Vector(Vector::LinSpaced(6, -.7, 1.1)),
              Vector((Vector(6) << 0, 0, 0, .4, -1.2, .8).finished())})
        {
            Matrix hess(nt, nt), numerical(nt, nt), coarse(nt, nt);
            error.weightedTangentHessian(z, w, hess);
            // log3 loses accuracy near pi, which second differences amplify
            // by 1 / h^2: take a larger step there (Richardson below removes
            // the truncation error)
            double h = angle > 2 ? 4e-3 : 2e-4;
            Vector delta(nt), y(z.size()), value(6);
            auto f = [&](int i, double si, int j, double sj)
            {
                delta.setZero();
                if (i >= 0)
                    delta[i] += si * h;
                if (j >= 0)
                    delta[j] += sj * h;
                error.tangentInputSpace().integrate(z, delta, y);
                error.evaluate(y, value);
                return w.dot(value);
            };
            const double f0 = f(-1, 0, -1, 0);
            // second differences at h and h / 2, Richardson-extrapolated
            // (the O(h^2) error is large near pi)
            for (Matrix *out : {&coarse, &numerical})
            {
                for (int i = 0; i < nt; ++i)
                {
                    (*out)(i, i) =
                        (f(i, 1, -1, 0) - 2 * f0 + f(i, -1, -1, 0)) / (h * h);
                    for (int j = 0; j < i; ++j)
                    {
                        (*out)(i, j) = (*out)(j, i) =
                            (f(i, 1, j, 1) - f(i, 1, j, -1) - f(i, -1, j, 1) +
                             f(i, -1, j, -1)) /
                            (4 * h * h);
                    }
                }
                h /= 2;
            }
            numerical = (4 * numerical - coarse) / 3;
            EXPECT_LT((hess - numerical).norm(), 2e-7 * (1 + numerical.norm()))
                << "angle " << angle << "\n"
                << (hess - numerical).cwiseAbs().maxCoeff();
            EXPECT_GT(hess.norm(), .1);
        }
    }
}

TEST(FrameKinematics, PoseErrorConfigurationAndTargetDerivativesZeroAndNearPi)
{
    Robot robot;
    PinocchioFramePose pose(robot.model, robot.space, "tool");
    PinocchioFramePoseError error(robot.model, robot.space, "tool");
    Vector target(7);
    pose.evaluate(robot.q, target);
    const Eigen::Quaterniond actual_orientation(target[6], target[3], target[4],
                                                target[5]);
    for (double angle : {0., .7, 3.141592653589793 - .01})
    {
        Vector z(robot.model->nq + 7);
        z << robot.q, target;
        const Eigen::Quaterniond rotation(
            Eigen::AngleAxisd(angle, Eigen::Vector3d(1, 2, 3).normalized()));
        Eigen::Quaterniond desired = actual_orientation * rotation;
        z.tail<4>() = 1.3 * desired.coeffs();
        z.segment<3>(robot.model->nq) += Eigen::Vector3d(.02, -.03, .01);
        Vector value(6);
        Matrix jac(6, robot.model->nv + 7);
        error.valueAndTangentLinearization(z, value, jac);
        EXPECT_LT((value.head<3>() - Eigen::Vector3d(-.02, .03, -.01)).norm(),
                  1e-12);
        EXPECT_NEAR(value.tail<3>().norm(), angle, 1e-10);
        EXPECT_LT(
            (jac - numericalTangent(error, z, angle > 3 ? 1e-5 : 1e-7)).norm(),
            angle > 3 ? 5e-6 : 3e-8);
        Vector opposite = z, other(6);
        opposite.tail<4>() *= -1;
        error.evaluate(opposite, other);
        EXPECT_LT((value - other).norm(), 1e-12);
        Matrix ambient(6, z.size()), retraction(z.size(), robot.model->nv + 7);
        error.jacobian(z, ambient);
        error.tangentInputSpace().retractionJacobian(z, retraction);
        EXPECT_LT((ambient * retraction - jac).norm(), 1e-11);
    }
    Vector z(robot.model->nq + 7), zero(6);
    z << robot.q, target;
    error.evaluate(z, zero);
    EXPECT_LT(zero.norm(), 1e-13);
}

TEST(FrameKinematics, AmbientDerivativesAtNonunitTrialConfigurations)
{
    Robot robot;
    PinocchioFramePositions positions(robot.model, robot.space,
                                      {"contact", "tool"});
    PinocchioFramePose pose(robot.model, robot.space, "tool");
    PinocchioFramePoseError error(robot.model, robot.space, "tool");
    PinocchioStep step(robot.space, .2);
    Vector target(7);
    pose.evaluate(robot.q, target);
    target.head<3>() += Eigen::Vector3d(.01, .02, -.01);
    target.tail<4>() *= 1.2;
    Vector q = robot.q;
    q.segment<4>(3) *= 1.05;
    Vector pose_input(q.size() + 7);
    pose_input << q, target;
    Vector step_input(q.size() + robot.model->nv);
    step_input << q, Vector::LinSpaced(robot.model->nv, -.1, .2);
    for (Function *function :
         std::vector<Function *>{&positions, &pose, &error, &step})
    {
        Vector input = function == &error
            ? pose_input
            : (function == &step ? step_input : q);
        Matrix jac(function->outputSize(), input.size()),
            numerical(jac.rows(), jac.cols());
        function->jacobian(input, jac);
        for (int k = 0; k < input.size(); ++k)
        {
            Vector plus = input, minus = input;
            Vector a(function->outputSize()), b(function->outputSize());
            plus[k] += 1e-7;
            minus[k] -= 1e-7;
            function->evaluate(plus, a);
            function->evaluate(minus, b);
            numerical.col(k) = (a - b) / (2e-7);
        }
        EXPECT_LT((jac - numerical).norm(), 3e-8);
    }
}

TEST(FrameKinematics, CompositeAndPlanarTrialCoordinates)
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
    model->addFrame(pin::Frame(
        "tool", continuous, 0,
        pin::SE3(Eigen::Matrix3d::Identity(), Eigen::Vector3d(.2, -.3, .4)),
        pin::OP_FRAME));
    auto space = std::make_shared<PinocchioConfiguration>(model);
    Vector q = pin::integrate(*model, pin::neutral(*model),
                              Vector::LinSpaced(model->nv, -.1, .3));
    q.segment<4>(3) *= 1.2;
    q.segment<2>(model->joints[planar].idx_q() + 2) *= .8;
    q.segment<2>(model->joints[continuous].idx_q()) *= 1.1;
    // composite/planar joints are not local exponentials per joint
    EXPECT_FALSE(PinocchioFramePositions(model, space, {"tool"}).hasHessian());
    PinocchioFramePose pose(model, space, "tool");
    Matrix jac(7, model->nq), numerical(7, model->nq);
    pose.jacobian(q, jac);
    for (int k = 0; k < q.size(); ++k)
    {
        Vector plus = q, minus = q, a(7), b(7);
        plus[k] += 1e-7;
        minus[k] -= 1e-7;
        pose.evaluate(plus, a);
        pose.evaluate(minus, b);
        numerical.col(k) = (a - b) / (2e-7);
    }
    EXPECT_LT((jac - numerical).norm(), 3e-8);
}

TEST(FrameKinematics, ValidationAndCloneOwnership)
{
    Robot robot;
    EXPECT_THROW(PinocchioFramePositions(robot.model, robot.space, {"missing"}),
                 std::invalid_argument);
    EXPECT_THROW(PinocchioFramePositions(robot.model, robot.space, {}),
                 std::invalid_argument);
    EXPECT_THROW(PinocchioFramePose(nullptr, robot.space, "tool"),
                 std::invalid_argument);
    auto workspace = std::make_shared<PinocchioModelWorkspace>(robot.model);
    PinocchioFramePoseError source(robot.model, robot.space, "tool", workspace);
    auto clone = source.clone();
    PinocchioFramePose pose(robot.model, robot.space, "tool");
    Vector target(7);
    pose.evaluate(robot.q, target);
    Vector z(robot.model->nq + 7), result(6);
    z << robot.q, target;
    clone->evaluate(z, result);
    EXPECT_LT(result.norm(), 1e-13);
    Vector invalid = z;
    invalid.segment<4>(3).setZero();
    EXPECT_THROW(clone->evaluate(invalid, result), std::invalid_argument);
    clone->evaluate(z, result);
    EXPECT_LT(result.norm(), 1e-13);
    z.tail<4>().setZero();
    EXPECT_THROW(clone->evaluate(z, result), std::invalid_argument);
    z.tail<4>().setConstant(std::numeric_limits<double>::quiet_NaN());
    EXPECT_THROW(clone->evaluate(z, result), std::invalid_argument);
}

TEST(FrameKinematics, RobotFunctionsShareContextAcrossMixedCalls)
{
    Robot robot;
    auto workspace = std::make_shared<PinocchioModelWorkspace>(robot.model);
    auto context = std::make_shared<EvaluationContext>();
    PinocchioRobotFunction tool(robot.model, robot.space,
                                RobotQuantity::FrameVelocity, "tool",
                                pin::LOCAL_WORLD_ALIGNED, false, workspace);
    PinocchioRobotFunction contact(robot.model, robot.space,
                                   RobotQuantity::FrameVelocity, "contact",
                                   pin::LOCAL_WORLD_ALIGNED, false, workspace);
    PinocchioRobotFunction acceleration(robot.model, robot.space,
                                        RobotQuantity::FrameAcceleration, "tool",
                                        pin::LOCAL_WORLD_ALIGNED, false, workspace);
    PinocchioRobotFunction gravity(robot.model, robot.space, RobotQuantity::Gravity,
                                   {}, pin::LOCAL_WORLD_ALIGNED, false, workspace);
    PinocchioFramePositions positions(robot.model, robot.space, {"tool"}, workspace);
    tool.setEvaluationContext(context);
    contact.setEvaluationContext(context);
    acceleration.setEvaluationContext(context);
    gravity.setEvaluationContext(context);
    positions.setEvaluationContext(context);
    auto independent = tool.clone();
    independent->setEvaluationContext(std::make_shared<EvaluationContext>());
    auto *reference = dynamic_cast<TangentFunction *>(independent.get());
    ASSERT_NE(reference, nullptr);
    Vector z(robot.model->nq + robot.model->nv);
    Vector za(robot.model->nq + 2 * robot.model->nv);
    Vector value(6), expected(6), other(6), position(3), torque(robot.model->nv);
    Matrix jac(6, 2 * robot.model->nv), expected_jac(6, 2 * robot.model->nv);
    Matrix other_jac(6, 2 * robot.model->nv), accel_jac(6, 3 * robot.model->nv);
    for (int trial = 0; trial < 3; ++trial)
    {
        z << pin::integrate(*robot.model, robot.q,
                            Vector::Constant(robot.model->nv, .03 * trial)),
            Vector::LinSpaced(robot.model->nv, -.2 + .1 * trial, .3);
        za << z, Vector::Constant(robot.model->nv, .05 * trial);
        tool.valueAndTangentLinearization(z, value, jac);
        contact.valueAndTangentLinearization(z, other, other_jac);
        positions.evaluate(z.head(robot.model->nq), position);
        acceleration.valueAndTangentLinearization(za, other, accel_jac);
        gravity.evaluate(z.head(robot.model->nq), torque);
        tool.valueAndTangentLinearization(z, value, jac);
        reference->valueAndTangentLinearization(z, expected, expected_jac);
        EXPECT_LT((value - expected).norm(), 1e-12);
        EXPECT_LT((jac - expected_jac).norm(), 1e-12);
        EXPECT_LT((jac - numericalTangent(tool, z)).norm(), 3e-8);
    }
    auto other_context = std::make_shared<EvaluationContext>();
    EXPECT_NE(workspace->forContext(context).get(),
              workspace->forContext(other_context).get());
}

TEST(FrameKinematics, InverseContactDynamicsSharesWorkspaceInEitherOrder)
{
    Robot robot;
    const int nq = robot.model->nq, nv = robot.model->nv;
    auto prototype = std::make_shared<PinocchioModelWorkspace>(robot.model);
    const std::vector<ContactSpec> contacts{{"tool", 3}, {"contact", 6}};
    Vector zd(nq + 2 * nv + 9), zv(nq + nv), torque(nv), expected_torque(nv),
        velocity(6), expected_velocity(6);
    Matrix jd(nv, 3 * nv + 9), expected_jd(nv, 3 * nv + 9), jv(6, 2 * nv),
        expected_jv(6, 2 * nv);
    zd << pin::integrate(*robot.model, robot.q, Vector::Constant(nv, .1)),
        Vector::LinSpaced(nv, -.3, .4), Vector::LinSpaced(nv, .5, -.2),
        Vector::LinSpaced(9, -2., 3.);
    zv << zd.head(nq + nv);
    // Independent references, each with a private workspace.
    PinocchioContactDynamics reference(robot.model, robot.space, contacts,
                                       Matrix(), true);
    PinocchioRobotFunction reference_velocity(
        robot.model, robot.space, RobotQuantity::FrameVelocity, "tool",
        pin::LOCAL_WORLD_ALIGNED, false);
    reference.valueAndTangentLinearization(zd, expected_torque, expected_jd);
    reference_velocity.valueAndTangentLinearization(zv, expected_velocity,
                                                    expected_jv);
    EXPECT_LT((expected_jd - numericalTangent(reference, zd)).norm(), 1e-6);
    for (bool dynamics_first : {true, false})
    {
        SCOPED_TRACE(dynamics_first ? "dynamics first" : "velocity first");
        auto context = std::make_shared<EvaluationContext>();
        PinocchioContactDynamics dynamics(robot.model, robot.space, contacts,
                                          Matrix(), true, prototype);
        PinocchioRobotFunction velocity_function(
            robot.model, robot.space, RobotQuantity::FrameVelocity, "tool",
            pin::LOCAL_WORLD_ALIGNED, false, prototype);
        dynamics.setEvaluationContext(context);
        velocity_function.setEvaluationContext(context);
        const auto &counters = prototype->forContext(context)->counters();
        if (dynamics_first)
        {
            dynamics.valueAndTangentLinearization(zd, torque, jd);
            velocity_function.valueAndTangentLinearization(zv, velocity, jv);
            // The velocity Jacobian reuses the RNEA-derivative kinematics.
            EXPECT_EQ(counters.kinematics_derivatives, 0);
            EXPECT_EQ(counters.joint_jacobians, 0);
        }
        else
        {
            velocity_function.valueAndTangentLinearization(zv, velocity, jv);
            dynamics.valueAndTangentLinearization(zd, torque, jd);
            EXPECT_EQ(counters.kinematics_derivatives, 1);
        }
        EXPECT_EQ(counters.inverse_dynamics_derivatives, 1);
        EXPECT_EQ(counters.inverse_dynamics, 0);
        EXPECT_EQ(counters.forward_kinematics, 1);
        EXPECT_EQ(counters.frame_placements, 1);
        EXPECT_LT((torque - expected_torque).norm(), 1e-12);
        EXPECT_LT((jd - expected_jd).norm(), 1e-12);
        EXPECT_LT((velocity - expected_velocity).norm(), 1e-12);
        EXPECT_LT((jv - expected_jv).norm(), 1e-12);
        // Value-only evaluation at another acceleration keeps the q-level
        // cache, and the velocity Jacobian stays valid at the same (q, v).
        Vector other = zd;
        other.segment(nq + nv, nv).array() += .7;
        dynamics.evaluate(other, torque);
        reference.evaluate(other, expected_torque);
        EXPECT_LT((torque - expected_torque).norm(), 1e-12);
        velocity_function.valueAndTangentLinearization(zv, velocity, jv);
        EXPECT_LT((jv - expected_jv).norm(), 1e-12);
        EXPECT_EQ(counters.forward_kinematics, 1);
        EXPECT_EQ(counters.frame_placements, 1);
        EXPECT_EQ(counters.inverse_dynamics, 1);
    }
}

TEST(FrameKinematics, AnalyticalDefectMatchesGenericSolve)
{
    auto model = std::make_shared<pin::Model>();
    auto joint = model->addJoint(0, pin::JointModelFreeFlyer(),
                                 pin::SE3::Identity(), "base");
    joint = model->addJoint(joint, pin::JointModelSpherical(),
                            pin::SE3::Random(), "ball");
    joint = model->addJoint(joint, pin::JointModelPlanar(), pin::SE3::Random(),
                            "planar");
    joint = model->addJoint(joint, pin::JointModelRUBZ(), pin::SE3::Random(),
                            "wheel");
    model->addJoint(joint, pin::JointModelRX(), pin::SE3::Random(), "hinge");
    auto configuration = std::make_shared<PinocchioConfiguration>(model);
    ProductSpace space({configuration, std::make_shared<EuclideanSpace>(3)});
    const int ns = space.stateSize(), nt = space.tangentSize();
    std::srand(7);
    for (double scale : {.1, .8, 1.5})
    {
        for (int trial = 0; trial < 5; ++trial)
        {
            Vector neutral(ns), from(ns), to(ns), gap(nt), defect(nt),
                reference(nt);
            space.neutral(neutral);
            space.integrate(neutral, Vector::Random(nt), from);
            space.integrate(from, scale * Vector::Random(nt), to);
            Matrix dfrom(nt, nt), dto(nt, nt), transport(nt, nt);
            space.linearizeDefect(from, to, gap, dfrom, dto, transport,
                                  reference);
            ASSERT_TRUE(space.analyticalDefect(from, to, gap, defect));
            EXPECT_LT((defect - reference).norm(),
                      1e-10 * (1 + reference.norm()));
            // The analytical transport agrees with the generic one.
            Matrix A = Matrix::Random(nt, nt), B = Matrix::Random(nt, 2),
                   A_reference = transport * A, B_reference = transport * B;
            space.applyDefectTransport(from, to, gap, transport, A, B);
            EXPECT_LT((A - A_reference).norm(), 1e-10 * A_reference.norm());
            EXPECT_LT((B - B_reference).norm(), 1e-10 * B_reference.norm());
        }
    }
    // Near the rotation cut the generic certified solve is requested.
    Vector from(ns), to(ns), gap(nt), defect(nt), step = Vector::Zero(nt);
    space.neutral(from);
    step(5) = std::acos(-1.) - 1e-7;
    space.integrate(from, step, to);
    space.difference(from, to, gap);
    EXPECT_FALSE(space.analyticalDefect(from, to, gap, defect));
}
