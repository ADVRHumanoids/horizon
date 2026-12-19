#include "horizon/reference.h"

#include <gtest/gtest.h>
#include <random>

using namespace horizon::reference;

namespace
{
constexpr double kDt = .01;
constexpr double kTol = 1e-9;

Eigen::Quaterniond randomQuaternion(std::mt19937 &rng)
{
    std::normal_distribution<double> n;
    return Eigen::Quaterniond(n(rng), n(rng), n(rng), n(rng)).normalized();
}

// Velocities and accelerations measured from the generated poses, the way a
// tracking controller sees them.
struct Motion
{
    std::vector<Eigen::Vector3d> p;
    std::vector<Eigen::Quaterniond> q;

    void push(const PoseGenerator &g)
    {
        p.push_back(g.state().position);
        q.push_back(g.state().orientation);
    }
    Eigen::Vector3d v(size_t k) const { return (p[k + 1] - p[k]) / kDt; }
    Eigen::Vector3d w(size_t k) const
    {
        return rotationVector(q[k + 1] * q[k].conjugate()) / kDt;
    }
    void expectWithin(const Limits &l) const
    {
        for (size_t k = 0; k + 1 < p.size(); ++k)
        {
            ASSERT_LE(v(k).norm(), l.speed + kTol) << k;
            ASSERT_LE(w(k).norm(), l.angular_speed + kTol) << k;
            if (k > 0)
            {
                ASSERT_LE((v(k) - v(k - 1)).norm(), l.acceleration * kDt + kTol) << k;
                ASSERT_LE((w(k) - w(k - 1)).norm(), l.angular_acceleration * kDt + 1e-6) << k;
            }
        }
    }
};
} // namespace

TEST(Reference, BrakingCurveIsTheDiscreteStoppingDistance)
{
    const double a = .7;
    for (int m = 0; m < 50; ++m)
    {
        for (double r : {0., .25, .73, .999})
        {
            const double distance = a * kDt * kDt * (m * (m + 1) / 2. + (m + 1) * r);
            EXPECT_NEAR(PoseGenerator::brakingSpeed(distance, a, kDt), (m + r) * a * kDt, 1e-12);
        }
    }
}

TEST(Reference, StaticGoalsAreNeverOvershot)
{
    // Any start at rest, any limits: monotone approach and exact landing.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(.01, 3.), l(.1, 3.);
    for (int trial = 0; trial < 200; ++trial)
    {
        const Limits limits{l(rng), l(rng), l(rng), l(rng)};
        PoseGenerator g(limits, kDt);
        g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
        const Eigen::Vector3d goal = Eigen::Vector3d(u(rng), -u(rng), u(rng)) / 3.;
        const Eigen::Quaterniond goal_q(Eigen::AngleAxisd(u(rng), Eigen::Vector3d(1, 2, 3).normalized()));
        double distance = goal.norm(), angle = rotationVector(goal_q).norm();
        for (int k = 0; k < 20000 && (distance > 0 || angle > 0); ++k)
        {
            g.step(goal, goal_q);
            const double d = (goal - g.state().position).norm();
            const double a = rotationVector(goal_q * g.state().orientation.conjugate()).norm();
            ASSERT_LE(d, distance + 1e-12) << trial << " " << k;
            ASSERT_LE(a, angle + 1e-9) << trial << " " << k;
            distance = d, angle = a < 1e-12 ? 0. : a;
        }
        ASSERT_EQ(distance, 0.) << trial;
        ASSERT_EQ(angle, 0.) << trial;
    }
}

TEST(Reference, StaticGoalIsReachedExactlyWithoutOvershoot)
{
    const Limits limits{.3, .5, 1., 2.};
    PoseGenerator g(limits, kDt);
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    const Eigen::Vector3d goal(.4, -.2, .1);
    const Eigen::Quaterniond goal_q(Eigen::AngleAxisd(2., Eigen::Vector3d(1, 1, 0).normalized()));
    Motion motion;
    motion.push(g);
    double distance = goal.norm(), angle = 2.;
    int reached = -1;
    for (int k = 0; k < 1000; ++k)
    {
        g.step(goal, goal_q);
        motion.push(g);
        const double d = (goal - g.state().position).norm();
        const double a = rotationVector(goal_q * g.state().orientation.conjugate()).norm();
        ASSERT_LE(d, distance + kTol) << "overshoot at " << k;
        ASSERT_LE(a, angle + kTol) << "angular overshoot at " << k;
        distance = d, angle = a;
        if (reached < 0 && d == 0 && g.state().orientation.isApprox(goal_q, 0))
        {
            reached = k;
        }
    }
    motion.expectWithin(limits);
    ASSERT_GE(reached, 0);
    // Lower bound: rest-to-rest, 2 rad at 1 rad/s and 2 rad/s^2 takes 2.5 s.
    EXPECT_GE(reached * kDt, 2.5 - 1e-6);
    EXPECT_LE(reached * kDt, 2.6);
    EXPECT_EQ(g.state().velocity.norm(), 0.);
    EXPECT_EQ(g.state().angular_velocity.norm(), 0.);
    EXPECT_NEAR(rotationVector(goal_q * g.state().orientation.conjugate()).norm(), 0., 1e-12);
}

TEST(Reference, JumpingGoalsKeepTheLimits)
{
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-1., 1.);
    const Limits limits{.5, 1., 1.5, 3.};
    PoseGenerator g(limits, kDt);
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    Motion motion;
    motion.push(g);
    Eigen::Vector3d goal = Eigen::Vector3d::Zero();
    Eigen::Quaterniond goal_q = Eigen::Quaterniond::Identity();
    for (int k = 0; k < 5000; ++k)
    {
        if (k % 37 == 0)
        {
            goal = Eigen::Vector3d(u(rng), u(rng), u(rng));
            goal_q = randomQuaternion(rng);
        }
        g.step(goal, goal_q);
        motion.push(g);
    }
    motion.expectWithin(limits);
}

TEST(Reference, OrientationTakesTheShortestRotation)
{
    PoseGenerator g(Limits{}, kDt);
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    // 3 rad about z written with w < 0 (the same rotation): still 3 rad
    // forwards, not 2 pi - 3 backwards.
    Eigen::Quaterniond goal(Eigen::AngleAxisd(3., Eigen::Vector3d::UnitZ()));
    goal.coeffs() *= -1;
    g.step(Eigen::Vector3d::Zero(), goal);
    EXPECT_GT(g.state().angular_velocity.z(), 0);
    // 3.5 rad about z is 2 pi - 3.5 the other way.
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    g.step(Eigen::Vector3d::Zero(),
           Eigen::Quaterniond(Eigen::AngleAxisd(3.5, Eigen::Vector3d::UnitZ())));
    EXPECT_LT(g.state().angular_velocity.z(), 0);
}

TEST(Reference, PreviewStartsAtTheStateAndMatchesTheSteps)
{
    PoseGenerator g(Limits{.4, .8, 1., 2.}, kDt);
    g.reset(Eigen::Vector3d(.1, 0, 0), Eigen::Quaterniond::Identity());
    const Eigen::Vector3d goal(.5, .3, -.2);
    const Eigen::Quaterniond goal_q(Eigen::AngleAxisd(1., Eigen::Vector3d::UnitY()));
    for (int k = 0; k < 20; ++k)
    {
        g.step(goal, goal_q); // start moving
    }
    Eigen::Matrix3Xd positions;
    Eigen::Matrix4Xd quaternions;
    const PoseState before = g.state();
    g.preview(goal, goal_q, 40, positions, quaternions);
    ASSERT_EQ(positions.cols(), 41);
    EXPECT_EQ(g.state().position, before.position);
    EXPECT_EQ(g.state().velocity, before.velocity);
    EXPECT_EQ(positions.col(0), before.position);
    for (int k = 1; k <= 40; ++k)
    {
        g.step(goal, goal_q);
        EXPECT_EQ(positions.col(k), g.state().position) << k;
        EXPECT_EQ(quaternions.col(k), g.state().orientation.coeffs()) << k;
    }
}

TEST(Reference, PreviewAlongAMovingGoalMatchesTheSteps)
{
    PoseGenerator g(Limits{.4, .8, 1., 2.}, kDt);
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    const int n = 50;
    Eigen::Matrix3Xd goals(3, n);
    Eigen::Matrix4Xd goal_q(4, n);
    for (int k = 0; k < n; ++k)
    {
        goals.col(k) = Eigen::Vector3d(std::cos(.1 * k), std::sin(.1 * k), 0.);
        goal_q.col(k) = Eigen::Quaterniond(Eigen::AngleAxisd(.05 * k, Eigen::Vector3d::UnitZ())).coeffs();
    }
    Eigen::Matrix3Xd positions;
    Eigen::Matrix4Xd quaternions;
    g.preview(goals, goal_q, positions, quaternions);
    for (int k = 0; k < n; ++k)
    {
        const Eigen::Vector4d c = goal_q.col(k);
        g.step(goals.col(k), Eigen::Quaterniond(c[3], c[0], c[1], c[2]));
        EXPECT_EQ(positions.col(k + 1), g.state().position) << k;
        EXPECT_EQ(quaternions.col(k + 1), g.state().orientation.coeffs()) << k;
    }
}

TEST(Reference, ClampingTheGoalAroundTheRobotStopsWindupWithinTheLimits)
{
    const Limits limits{1., 2., 1., 2.};
    PoseGenerator g(limits, kDt);
    g.reset(Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity());
    const Eigen::Vector3d robot = Eigen::Vector3d::Zero(); // stuck
    const Eigen::Quaterniond robot_q = Eigen::Quaterniond::Identity();
    const Eigen::Vector3d far(2., 0, 0);
    const Eigen::Quaterniond far_q(Eigen::AngleAxisd(3., Eigen::Vector3d::UnitX()));
    Motion motion;
    motion.push(g);
    for (int k = 0; k < 300; ++k)
    {
        g.step(clampToBall(far, robot, .1), clampRotation(far_q, robot_q, .2));
        motion.push(g);
        ASSERT_LE(g.state().position.norm(), .1 + 1e-12);
        ASSERT_LE(rotationVector(g.state().orientation).norm(), .2 + 1e-9);
    }
    motion.expectWithin(limits);
    EXPECT_NEAR(rotationVector(clampRotation(far_q, robot_q, .2)).norm(), .2, 1e-12);
    EXPECT_TRUE(clampRotation(robot_q, far_q, 4.).isApprox(robot_q));
}

TEST(Reference, ClampsAndValidation)
{
    EXPECT_TRUE(clampToBall(Eigen::Vector3d(2, 0, 0), Eigen::Vector3d::Zero(), 1.)
                    .isApprox(Eigen::Vector3d(1, 0, 0)));
    EXPECT_EQ(clampToBall(Eigen::Vector3d(.5, 0, 0), Eigen::Vector3d::Zero(), 1.),
              Eigen::Vector3d(.5, 0, 0));
    EXPECT_EQ(clampToBox(Eigen::Vector3d(2, -2, .5), -Eigen::Vector3d::Ones(),
                         Eigen::Vector3d::Ones()),
              Eigen::Vector3d(1, -1, .5));
    EXPECT_THROW(PoseGenerator(Limits{0., 1., 1., 1.}, kDt), std::invalid_argument);
    EXPECT_THROW(PoseGenerator(Limits{}, 0.), std::invalid_argument);
}
