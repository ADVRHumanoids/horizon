// The QP backends against the KKT conditions of randomly generated convex QPs
// with equalities, one- and two-sided inequalities and open rows. Every backend
// must return primal feasible points with stationarity, complementarity and
// the sign convention  H x + g + A'y = 0  (y > 0: upper side active).
#include <gtest/gtest.h>

#include <random>

#include "ilqr/qp_solver.h"

using namespace horizon::ilqr;

namespace
{
const double inf = std::numeric_limits<double>::infinity();

QpProblem randomQp(std::mt19937 &rng, int n, int equalities, int inequalities)
{
    std::normal_distribution<double> normal;
    auto M = [&](int r, int c)
    {
        Eigen::MatrixXd X(r, c);
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < c; ++j)
                X(i, j) = normal(rng);
        return X;
    };
    QpProblem qp;
    Eigen::MatrixXd L = M(n, n);
    qp.H = L.transpose() * L + 0.1 * Eigen::MatrixXd::Identity(n, n);
    qp.g = M(n, 1);
    const int m = equalities + inequalities;
    qp.A = M(m, n);
    qp.l.resize(m);
    qp.u.resize(m);
    // A point that satisfies everything keeps the problem feasible.
    Eigen::VectorXd x = M(n, 1);
    Eigen::VectorXd ax = qp.A * x;
    for (int i = 0; i < m; ++i)
    {
        if (i < equalities)
        {
            qp.l[i] = qp.u[i] = ax[i];
            continue;
        }
        switch (i % 3)
        {
        case 0: // two-sided, usually active near the optimum
            qp.l[i] = ax[i] - 0.05;
            qp.u[i] = ax[i] + 0.05;
            break;
        case 1: // only an upper bound
            qp.l[i] = -inf;
            qp.u[i] = ax[i] + 0.02;
            break;
        default: // only a lower bound
            qp.l[i] = ax[i] - 0.02;
            qp.u[i] = inf;
        }
    }
    return qp;
}
} // namespace

class QpBackends : public ::testing::TestWithParam<std::string>
{
};

TEST_P(QpBackends, SatisfyKktConditions)
{
    // Tight tolerances: this checks the wrappers (layout, signs, open sides),
    // not the backends' default accuracy.
    QpSettings tight;
    tight.tolerance = 1e-10;
    auto solver = makeQpSolver(GetParam(), tight);
    std::mt19937 rng(7);
    int active = 0; // inequality rows that bind: the test must exercise them
    for (int trial = 0; trial < 20; ++trial)
    {
        const int n = 6 + trial, eq = trial % 4, in = 4 + trial;
        QpProblem qp = randomQp(rng, n, eq, in);
        QpResult r = solver->solve(qp);
        ASSERT_TRUE(r.solved) << GetParam() << " trial " << trial << ": " << r.status;
        const double tol = 5e-6;
        EXPECT_LT((qp.H * r.x + qp.g + qp.A.transpose() * r.y).lpNorm<Eigen::Infinity>(), tol)
            << GetParam() << " stationarity, trial " << trial;
        Eigen::VectorXd ax = qp.A * r.x;
        for (int i = 0; i < ax.size(); ++i)
        {
            EXPECT_GE(ax[i], qp.l[i] - tol) << GetParam() << " row " << i;
            EXPECT_LE(ax[i], qp.u[i] + tol) << GetParam() << " row " << i;
            // Complementarity and sign: y > 0 only at the upper side, y < 0 only at the lower.
            if (qp.l[i] != qp.u[i])
            {
                active += std::abs(r.y[i]) > tol;
                if (r.y[i] > tol)
                    EXPECT_NEAR(ax[i], qp.u[i], tol) << GetParam() << " upper row " << i;
                if (r.y[i] < -tol)
                    EXPECT_NEAR(ax[i], qp.l[i], tol) << GetParam() << " lower row " << i;
            }
        }
    }
    EXPECT_GT(active, 20) << GetParam();
}

TEST_P(QpBackends, WarmStartedSequenceAgreesWithColdSolves)
{
    // A sequence of slowly changing problems of one size, as consecutive
    // real-time iterations produce: each warm (hot) started solve must match
    // a cold solve of the same problem.
    auto warm = makeQpSolver(GetParam());
    std::mt19937 rng(3);
    std::normal_distribution<double> normal;
    QpProblem qp = randomQp(rng, 12, 3, 16);
    int warm_iterations = 0, cold_iterations = 0;
    for (int step = 0; step < 15; ++step)
    {
        QpResult w = warm->solve(qp);
        auto cold = makeQpSolver(GetParam());
        QpResult c = cold->solve(qp);
        if (step > 0)
        {
            warm_iterations += w.iterations;
            cold_iterations += c.iterations;
        }
        ASSERT_TRUE(w.solved && c.solved) << GetParam() << " step " << step << ": " << w.status;
        EXPECT_LT((w.x - c.x).lpNorm<Eigen::Infinity>(), 1e-5) << GetParam() << " step " << step;
        for (int i = 0; i < qp.g.size(); ++i)
            qp.g[i] += 0.05 * normal(rng);
        for (int i = 0; i < qp.l.size(); ++i)
        {
            if (qp.l[i] != qp.u[i] && std::isfinite(qp.u[i]))
                qp.u[i] += 0.005 * std::abs(normal(rng)); // only relax: stays feasible
            if (qp.l[i] != qp.u[i] && std::isfinite(qp.l[i]))
                qp.l[i] -= 0.005 * std::abs(normal(rng));
        }
        qp.H += 0.01 * Eigen::MatrixXd::Identity(qp.H.rows(), qp.H.cols());
    }
    std::cout << GetParam() << ": iterations warm " << warm_iterations << ", cold " << cold_iterations << "\n";
    // Warm starting must pay off for the active-set (DAQP) and ADMM (OSQP)
    // backends. ProxQP's outer proximal loop takes a handful of iterations
    // either way (its penalties restart each solve): it must not get worse.
    if (GetParam() == "proxqp")
        EXPECT_LE(warm_iterations, 1.25 * cold_iterations) << GetParam();
    else
        EXPECT_LT(warm_iterations, cold_iterations) << GetParam();
}

TEST_P(QpBackends, ChangedBoundsOfTheSameSizeAreHonoured)
{
    // The initial-state QPs of a tiny IK: min |x - 2|^2 over x = x0 + dx with
    // the state bounds of x and an inequality x0 + x1 <= c. A second problem
    // of the same size only changes c and x0: it must not see the first.
    auto solve = [](QpSolver &solver, Eigen::Vector2d x0, double c)
    {
        QpProblem qp;
        qp.H = 2 * Eigen::Matrix2d::Identity();
        qp.g = 2 * (x0 - Eigen::Vector2d(2, 2));
        qp.A.resize(3, 2);
        qp.A << 1, 0, 0, 1, 1, 1;
        qp.l = Eigen::Vector3d(-10 - x0[0], -10 - x0[1], -inf);
        qp.u = Eigen::Vector3d(.3 - x0[0], 10 - x0[1], c - x0.sum());
        QpResult r = solver.solve(qp);
        EXPECT_TRUE(r.solved) << r.status;
        return Eigen::Vector2d(x0 + r.x);
    };
    auto solver = makeQpSolver(GetParam());
    EXPECT_LT((solve(*solver, {0, 0}, 1.) - Eigen::Vector2d(.3, .7)).norm(), 1e-5) << GetParam();
    EXPECT_LT((solve(*solver, {.3, .7}, .5) - Eigen::Vector2d(.25, .25)).norm(), 1e-5) << GetParam();
}

INSTANTIATE_TEST_SUITE_P(Backends, QpBackends, ::testing::ValuesIn(availableQpSolvers()));

TEST(QpBackends, UnknownBackendThrows)
{
    EXPECT_THROW(makeQpSolver("nope"), std::invalid_argument);
}
