#include "ilqr/ilqr.h"
#include <casadi/casadi.hpp>
#include <cmath>
#include <gtest/gtest.h>

using horizon::IterativeLQR;
using Vector = Eigen::VectorXd;
namespace cs = casadi;

class Regularization
    : public testing::TestWithParam<std::tuple<std::string, bool>>
{
};

TEST(RegularizationAdaptive, QuadraticModelAgreesOnFullSteps)
{
    // On a quadratic problem the model predicts the merit change exactly.
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    IterativeLQR s(cs::Function("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"}), 3,
                   {{"ilqr.regularization", std::string("adaptive")},
                    {"ilqr.merit_der_threshold", 1e-12}});
    s.setCost({0, 1, 2},
              cs::Function("effort", {x, u}, {.15 * u * u}, {"x", "u"}, {"l"}));
    s.setFinalCost(cs::Function("target", {x, u}, {.5 * (x - 1) * (x - 1)},
                                {"x", "u"}, {"l"}));
    s.fixInitialState(Vector::Zero(1));
    int checked = 0;
    s.setIterationCallback(
        [&](const auto &r)
        {
            if (r.accepted && r.alpha == 1 && r.predicted_reduction > 1e-12)
            {
                ++checked;
                EXPECT_NEAR(r.model_agreement, 1., 1e-7);
            }
            return true;
        });
    ASSERT_TRUE(s.solve(80));
    EXPECT_GT(checked, 0);
    EXPECT_NEAR(s.input(0)[0], 1. / 3.1, 1e-7);
    EXPECT_NEAR(s.state(3)[0], 3. / 3.1, 1e-7);
}

TEST_P(Regularization, BoundActivationAndRelease)
{
    auto [mode, kkt] = GetParam();
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    IterativeLQR s(cs::Function("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"}), 2,
                   {{"ilqr.regularization", mode},
                    {"ilqr.use_kkt_solver", int(kkt)},
                    {"ilqr.enable_auglag", 1},
                    {"ilqr.constraint_violation_threshold", 1e-8},
                    {"ilqr.merit_der_threshold", 1e-12}});
    s.fixInitialState(Vector::Zero(1));
    s.setInputBounds(-.2, .2);
    s.setCost({0, 1},
              cs::Function("effort", {x, u}, {.1 * u * u}, {"x", "u"}, {"l"}));
    s.setFinalCost(
        cs::Function("target", {x, u}, {(x - 1) * (x - 1)}, {"x", "u"}, {"l"}));
    ASSERT_TRUE(s.solve(300));
    EXPECT_NEAR(s.state(2)[0], .4, 1e-6);
    s.setFinalCost(cs::Function("target", {x, u}, {x * x}, {"x", "u"}, {"l"}));
    ASSERT_TRUE(s.solve(300));
    EXPECT_NEAR(s.state(2)[0], 0, 1e-6);
}

TEST_P(Regularization, InconsistentEqualitiesFailAndPreserveAcceptedState)
{
    auto [mode, kkt] = GetParam();
    if (kkt)
    {
        // The legacy KKT backend throws on a singular KKT matrix.
        GTEST_SKIP();
    }
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    IterativeLQR s(
        cs::Function("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"}), 2,
        {{"ilqr.regularization", mode}, {"ilqr.use_kkt_solver", int(kkt)}});
    s.fixInitialState(Vector::Zero(1));
    s.setConstraint({2},
                    cs::Function("impossible", {x, u},
                                 {cs::SX::vertcat({x - 1, x - 2})}, {"x", "u"},
                                 {"h"}));
    EXPECT_FALSE(s.solve(20));
    EXPECT_TRUE(s.getStateTrajectory().allFinite());
    EXPECT_NEAR(s.state(0)[0], 0., 1e-12);
}

TEST_P(Regularization, BacktracksNonfiniteTrials)
{
    auto [mode, kkt] = GetParam();
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    IterativeLQR s(cs::Function("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"}), 1,
                   {{"ilqr.regularization", mode},
                    {"ilqr.use_kkt_solver", int(kkt)},
                    {"ilqr.merit_der_threshold", 1e-12}});
    s.fixInitialState(Vector::Ones(1));
    s.setStateInitialGuess(Vector::Ones(1));
    s.setFinalCost(cs::Function("target", {x, u},
                                {cs::SX::pow(cs::SX::sqrt(x) - .1, 2)},
                                {"x", "u"}, {"l"}));
    ASSERT_TRUE(s.solve(80));
    EXPECT_NEAR(s.state(1)[0], .01, 1e-6);
}

INSTANTIATE_TEST_SUITE_P(ModesAndBackends, Regularization,
                         testing::Combine(testing::Values(std::string("legacy"),
                                                          std::string("adaptive")),
                                          testing::Bool()));

TEST(RegularizationOptions, RejectsRemovedGlobalizationsAndUnknownModes)
{
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    cs::Function dyn("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"});
    for (const char *removed : {"lm_merit", "filter_sqp"})
    {
        EXPECT_THROW(
            IterativeLQR(dyn, 2, {{"ilqr.globalization", std::string(removed)}}),
            std::invalid_argument);
    }
    EXPECT_NO_THROW(
        IterativeLQR(dyn, 2, {{"ilqr.globalization", std::string("legacy")}}));
    EXPECT_THROW(
        IterativeLQR(dyn, 2, {{"ilqr.regularization", std::string("lm")}}),
        std::invalid_argument);
}

TEST(Options, UnknownKeysAreRejectedWithASuggestion)
{
    auto x = cs::SX::sym("x"), u = cs::SX::sym("u");
    cs::Function dyn("dyn", {x, u}, {x + u}, {"x", "u"}, {"f"});
    try
    {
        IterativeLQR(dyn, 2, {{"ilqr.merit_der_treshold", 1e-9}});
        FAIL() << "a misspelled option was accepted";
    }
    catch (const std::invalid_argument &error)
    {
        EXPECT_NE(std::string(error.what()).find("ilqr.merit_der_threshold"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_THROW(IterativeLQR(dyn, 2, {{"ilq.huu_reg", 1.}}),
                 std::invalid_argument);
    // HPIPM arguments pass through by name.
    EXPECT_NO_THROW(IterativeLQR(dyn, 2, {{"ilqr.hpipm.arg.mu0", 10.}}));
}
