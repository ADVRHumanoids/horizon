#ifndef ILQR_IMPL_H
#define ILQR_IMPL_H

#include <cmath>

#include "horizon/wrapped_function.h"
#include "ilqr.h"

using namespace horizon;
using namespace casadi_utils;

namespace cs = casadi;

extern thread_local utils::Timer::TocCallback on_timer_toc;

namespace horizon::ilqr
{
// Thrown by backward_pass() in RTI mode when no regularization makes the
// Hessian positive definite (nonfinite derivatives): solve() keeps the current
// trajectory for this tick instead of failing the controller.
struct RegularizationLimit : std::runtime_error
{
    using std::runtime_error::runtime_error;
};
} // namespace horizon::ilqr

struct IterativeLQR::GlobalizationModel
{
    Eigen::SparseMatrix<double> H, J;
    Eigen::VectorXd g, residual, scale;
    // Rows after hard_begin are fixed state/control equality bounds.
    int hard_begin = 0, dynamics_rows = 0;
    double cost = 0, violation = 0, stationarity = 0;
    // Largest least-squares KKT multiplier of the residual rows, when the
    // stationarity projection was computed (near feasibility); else inf.
    double multiplier = std::numeric_limits<double>::infinity();
};

struct IterativeLQR::FunctionWorkspace
{
    ilqr::FunctionSpec spec;
    std::unique_ptr<ilqr::Function> function;
    casadi_utils::WrappedFunction local;
    Eigen::VectorXd z, value, weights, localGradient;
    Eigen::MatrixXd jac, hess, directions, localJac, tangentJac, tangentHess,
        localHess;
    FunctionWorkspace(const ilqr::FunctionSpec &spec, int ns, int nu);
    FunctionWorkspace(const FunctionWorkspace &other);
    void setInput(VecConstRef x, VecConstRef u, int k,
                  const ParameterMapPtr &params);
    void setDirections(MatConstRef retraction, int nu);
    void evaluateLocal();
    ilqr::TangentFunction *matchingTangent(const ilqr::StateSpace *space);
    void linearizeLocal(const ilqr::StateSpace *space,
                        const ilqr::StageGeometry &geometry, int nu);
};

struct IterativeLQR::Dynamics
{

  public:
    // dynamics function
    casadi_utils::WrappedFunction f;

    // dynamics jacobian
    casadi_utils::WrappedFunction df;
    casadi_utils::WrappedFunction local;

    std::shared_ptr<FunctionWorkspace> native;
    std::shared_ptr<const ilqr::StateSpace> space;
    std::shared_ptr<ilqr::StateSpaceWorkspace> geometry;
    Eigen::MatrixXd localA, localB, Rx, Dfrom, Dto, projection, transport;
    Eigen::VectorXd gap;

    // parameters
    ParameterMapPtr param;

    // df/dx
    const Eigen::MatrixXd &A() const;

    // df/du
    const Eigen::MatrixXd &B() const;

    // defect (or gap)
    Eigen::VectorXd d;

    // Keep Dfrom, the derivative of the gap with respect to the stored next
    // state, valid on every linearization. Non-legacy globalizations map the
    // step-solver defect rows back to the gap with it.
    bool defect_jacobian = false;

    Dynamics(int nx, int nu);

    VecConstRef integrate(VecConstRef x, VecConstRef u, int k);

    void linearize(VecConstRef x, VecConstRef u, VecConstRef xnext, int k);

    void computeDefect(VecConstRef x, VecConstRef u, VecConstRef xnext, int k,
                       Eigen::VectorXd &d);

    void setDynamics(casadi::Function f);

    static casadi::Function Jacobian(const casadi::Function &f);
};

struct IterativeLQR::ConstraintEntity
{
    typedef std::shared_ptr<ConstraintEntity> Ptr;

    // constraint function
    casadi_utils::WrappedFunction f;

    // constraint jacobian
    casadi_utils::WrappedFunction df;
    casadi_utils::WrappedFunction local;

    std::shared_ptr<FunctionWorkspace> native;
    std::string name;
    utils::TimerName _timer_name, _local_timer_name;
    Eigen::MatrixXd nativeC, nativeD;
    std::map<int, Eigen::VectorXd> targets;
    std::string getName() const
    {
        return native ? name : f.function().name();
    }
    Ptr clone() const;

    // parameter map
    ParameterMapPtr param;

    // indices
    std::vector<int> indices;

    // dh/dx
    const Eigen::MatrixXd &C() const;

    // dh/du
    const Eigen::MatrixXd &D() const;

    // constraint violation h(x, u) - hdes
    VecConstRef h() const;

    // valid flag
    bool is_valid() const;

    ConstraintEntity();

    void linearize(VecConstRef x, VecConstRef u, int k);
    void linearizeLocal(VecConstRef x, VecConstRef u, int k,
                        const ilqr::StateSpace *space,
                        const ilqr::StageGeometry &geometry);

    void evaluate(VecConstRef x, VecConstRef u, int k);

    void setConstraint(casadi::Function h);

    void setConstraint(casadi::Function h, casadi::Function dh);

    void setTargetValue(const Eigen::VectorXd &hdes);

    static casadi::Function Jacobian(const casadi::Function &h);

  private:
    // desired value
    Eigen::VectorXd _hdes;

    // computed value
    Eigen::VectorXd _hvalue;
};

struct IterativeLQR::Constraint
{
    // dh/dx
    const Eigen::MatrixXd &C() const;

    // dh/du
    const Eigen::MatrixXd &D() const;

    // constraint violation f(x, u)
    VecConstRef h() const;

    // overwrite the linearized constraint value (second-order correction)
    void setH(VecConstRef h)
    {
        _h = h;
    }

    // size getter
    int size() const;

    // valid flag
    bool is_valid() const;

    Constraint(int nx, int nu);

    void linearize(VecConstRef x, VecConstRef u, int k);

    void evaluate(VecConstRef x, VecConstRef u, int k);

    void addConstraint(ConstraintEntity::Ptr h);

    void clear();

    std::vector<ConstraintEntity::Ptr> items;
    std::shared_ptr<const ilqr::StateSpace> space;
    std::shared_ptr<ilqr::StateSpaceWorkspace> geometry;

  private:
    Eigen::MatrixXd _C;
    Eigen::MatrixXd _Clocal, _Rx;
    Eigen::MatrixXd _D;
    Eigen::VectorXd _h;
};

struct IterativeLQR::CostEntityBase
{
    typedef std::shared_ptr<CostEntityBase> Ptr;

    // parameters
    ParameterMapPtr param;

    // indices
    std::vector<int> indices;

    utils::TimerName _timer_name, _derivative_timer_name;

    /* Quadratized cost */
    virtual VecConstRef q() const
    {
        return _q;
    }

    virtual VecConstRef r() const
    {
        return _r;
    }

    virtual double evaluate(VecConstRef x, VecConstRef u, int k) = 0;

    virtual void quadratize(VecConstRef x, VecConstRef u, int k,
                            Eigen::MatrixXd &Q, Eigen::MatrixXd &R,
                            Eigen::MatrixXd &P) = 0;

    virtual bool quadratizeLocal(VecConstRef, VecConstRef, int,
                                 const ilqr::StateSpace *,
                                 const ilqr::StageGeometry &, Eigen::MatrixXd &,
                                 Eigen::MatrixXd &, Eigen::MatrixXd &,
                                 Eigen::VectorXd &, Eigen::VectorXd &)
    {
        return false;
    }

    virtual void synchronizeIndices(int)
    {
    }
    virtual std::string getName() = 0;
    virtual Ptr clone() const = 0;
    virtual bool gaussNewton() const
    {
        return false;
    }

    virtual double getCostEvaluated() const
    {
        return _cost_eval;
    }

    virtual ~CostEntityBase() = default;

  protected:
    Eigen::VectorXd _q, _r;
    double _cost_eval = 0;
};

struct IterativeLQR::BoundAuglagCostEntity : CostEntityBase
{
    typedef std::shared_ptr<BoundAuglagCostEntity> Ptr;

    BoundAuglagCostEntity(int N, VecConstRef xlb, VecConstRef xub,
                          VecConstRef ulb, VecConstRef uub);

    void setRho(double rho);

    double evaluate(VecConstRef x, VecConstRef u, int k) override;

    void quadratize(VecConstRef x, VecConstRef u, int k, Eigen::MatrixXd &Q,
                    Eigen::MatrixXd &R, Eigen::MatrixXd &P) override;

    bool quadratizeLocal(VecConstRef, VecConstRef, int,
                         const ilqr::StateSpace *, const ilqr::StageGeometry &,
                         Eigen::MatrixXd &, Eigen::MatrixXd &,
                         Eigen::MatrixXd &, Eigen::VectorXd &,
                         Eigen::VectorXd &) override
    {
        // Disabled penalties require neither ambient buffers nor geometry.
        if (_rho != 0)
        {
            return false;
        }
        _q.setZero();
        _r.setZero();
        _cost_eval = 0;
        return true;
    }

    std::string getName();
    CostEntityBase::Ptr clone() const override
    {
        return std::make_shared<BoundAuglagCostEntity>(*this);
    }

    void update_lam(VecConstRef x, VecConstRef u, int k);
    double multiplierResidual(VecConstRef x, VecConstRef u, int k) const;
    void resetStateMultiplier(int i)
    {
        _xlam(i) = 0;
    }
    void resetInputMultiplier(int i)
    {
        _ulam(i) = 0;
    }

    VecConstRef getStateMultiplier() const;

    VecConstRef getInputMultiplier() const;

  private:
    VecConstRef _xlb, _xub;
    VecConstRef _ulb, _uub;

    Eigen::VectorXd _xlam, _ulam;
    double _rho;

    const int _N;
};

struct IterativeLQR::IntermediateCostEntity : CostEntityBase
{
    typedef std::shared_ptr<IntermediateCostEntity> Ptr;
    bool gauss_newton = false;
    bool gaussNewton() const override
    {
        return gauss_newton;
    }

    // set cost
    void setCost(casadi::Function l, casadi::Function dl, casadi::Function ddl);

    VecConstRef q() const override;
    VecConstRef r() const override;

    double evaluate(VecConstRef x, VecConstRef u, int k) override;

    void quadratize(VecConstRef x, VecConstRef u, int k, Eigen::MatrixXd &Q,
                    Eigen::MatrixXd &R, Eigen::MatrixXd &P) override;
    bool quadratizeLocal(VecConstRef x, VecConstRef u, int k,
                         const ilqr::StateSpace *space,
                         const ilqr::StageGeometry &geometry,
                         Eigen::MatrixXd &Q, Eigen::MatrixXd &R,
                         Eigen::MatrixXd &P, Eigen::VectorXd &q,
                         Eigen::VectorXd &r) override;
    /** Local accumulation blocks {cost, q, r, Q, R, P} in tangent coordinates. */
    casadi_utils::WrappedFunction local;

    std::string getName();
    CostEntityBase::Ptr clone() const override
    {
        return std::make_shared<IntermediateCostEntity>(*this);
    }

    static casadi::Function Gradient(const casadi::Function &f);
    static casadi::Function Hessian(const casadi::Function &df);
    /** {value, jac, hess} local derivatives -> {cost, q, r, Q, R, P}. */
    static casadi::Function LocalBlocks(const casadi::Function &local, int nt,
                                        int nu, bool gauss_newton);

  private:
    Eigen::MatrixXd _localCost;
    // original cost
    casadi_utils::WrappedFunction l;

    // cost gradient
    casadi_utils::WrappedFunction dl;

    // cost hessian
    casadi_utils::WrappedFunction ddl;
};

struct IterativeLQR::IntermediateResidualEntity : CostEntityBase
{
    typedef std::shared_ptr<IntermediateResidualEntity> Ptr;

    void setResidual(casadi::Function res, casadi::Function dres);

    double evaluate(VecConstRef x, VecConstRef u, int k) override;

    void quadratize(VecConstRef x, VecConstRef u, int k, Eigen::MatrixXd &Q,
                    Eigen::MatrixXd &R, Eigen::MatrixXd &P) override;

    std::string getName();
    CostEntityBase::Ptr clone() const override
    {
        return std::make_shared<IntermediateResidualEntity>(*this);
    }

    static casadi::Function Jacobian(const casadi::Function &f);

  private:
    // original residual
    casadi_utils::WrappedFunction res;

    // residual jacobian
    casadi_utils::WrappedFunction dres;
};

struct IterativeLQR::ManagedCostEntity : CostEntityBase
{
    std::shared_ptr<FunctionWorkspace> workspace;
    std::string name;
    bool residual;
    // Residuals only: add sum_i r_i hess(r_i) and project the residual
    // Hessian onto the PSD cone (requires a weighted stage Hessian).
    bool exact_hessian = false;
    std::shared_ptr<const ilqr::StateSpace> state_space;
    bool gaussNewton() const override
    {
        return residual;
    }
    ManagedCostEntity(const ilqr::FunctionSpec &spec, std::string name,
                      bool residual, int ns, int nu);
    CostEntityBase::Ptr clone() const override;
    bool quadratizeLocal(VecConstRef x, VecConstRef u, int k,
                         const ilqr::StateSpace *space,
                         const ilqr::StageGeometry &geometry,
                         Eigen::MatrixXd &Q, Eigen::MatrixXd &R,
                         Eigen::MatrixXd &P, Eigen::VectorXd &q,
                         Eigen::VectorXd &r) override;
    std::string getName() override
    {
        return name;
    }
    double evaluate(VecConstRef x, VecConstRef u, int k) override;
    void quadratize(VecConstRef x, VecConstRef u, int k, Eigen::MatrixXd &Q,
                    Eigen::MatrixXd &R, Eigen::MatrixXd &P) override;
};

struct IterativeLQR::IntermediateCost
{

    /* Quadratized cost */
    const Eigen::MatrixXd &Q() const;
    VecConstRef q() const;
    const Eigen::MatrixXd &R() const;
    VecConstRef r() const;
    const Eigen::MatrixXd &P() const;

    IntermediateCost(int nx, int nu);

    void addCost(CostEntityBase::Ptr cost);

    double evaluate(VecConstRef x, VecConstRef u, int k);
    void quadratize(VecConstRef x, VecConstRef u, int k);

    void clear();

    std::vector<CostEntityBase::Ptr> items;
    std::shared_ptr<const ilqr::StateSpace> space;
    std::shared_ptr<ilqr::StateSpaceWorkspace> geometry;
    double scale = 1.0;

  private:
    Eigen::MatrixXd _Q, _R, _P;
    Eigen::VectorXd _q, _r;
    Eigen::MatrixXd _Qlocal, _Plocal, _Rx, _curvature, _product;
    Eigen::VectorXd _qlocal;
    Eigen::VectorXd _curvatureGradient;
};

struct IterativeLQR::Temporaries
{
    /* Backward pass */

    // temporary for s + S*d
    Eigen::MatrixXd s_plus_S_d;

    // temporary for S*A
    Eigen::MatrixXd S_A;

    // sparse views of the dynamics Jacobians (ilqr.sparse_dynamics), used
    // when sparse_A / sparse_B; S*B for the sparse Huu
    Eigen::SparseMatrix<double> A_sparse, B_sparse;
    bool sparse_A = false, sparse_B = false;
    Eigen::MatrixXd S_B;

    // constraint handling: the constraint to go (copied, as the handler
    // refills it), its rows with input dependence, and their indices
    Eigen::MatrixXd Ctg, Dtg, Cp, Dp;
    Eigen::VectorXd htg, hp;
    std::vector<int> kept_rows;

    // feasible constraint
    Eigen::MatrixXd Cf, Df;
    Eigen::VectorXd hf;

    // cod of constraint
    Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> ccod;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> cqr;
    Eigen::BDCSVD<Eigen::MatrixXd> csvd;
    Eigen::MatrixXd codQ;
    Eigen::PermutationMatrix<Eigen::Dynamic> codP;

    // quadratized value function
    Eigen::MatrixXd Huu;
    Eigen::MatrixXd Hux;
    Eigen::MatrixXd Hxx;
    Eigen::VectorXd hx;
    Eigen::VectorXd hu;

    // temporary for kkt rhs
    Eigen::MatrixXd kkt;
    Eigen::MatrixXd kx0;

    // lu for kkt matrix
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr;
    Eigen::LDLT<Eigen::MatrixXd> ldlt;

    // kkt solution
    Eigen::MatrixXd u_lam;

    // infeasible component of constraint
    Eigen::MatrixXd Cinf;
    Eigen::MatrixXd Dinf;
    Eigen::VectorXd hinf;

    // optimal state computation
    // (note: only for initial state x[0])
    Eigen::FullPivLU<Eigen::MatrixXd> x_lu;
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> x_qr;
    Eigen::LDLT<Eigen::MatrixXd> x_ldlt;
    Eigen::MatrixXd x_kkt;
    Eigen::VectorXd x_k0;
    Eigen::VectorXd dx_lam;

    /* Forward pass */
    Eigen::VectorXd dx;
    Eigen::VectorXd du;
    Eigen::VectorXd defect;
};

struct IterativeLQR::ConstraintToGo
{
    ConstraintToGo(int nx, int nu);

    void set(MatConstRef C, VecConstRef h);

    void set(const Constraint &constr);

    // As / Bs: optional sparse copies of A / B, used instead when given
    void propagate_backwards(MatConstRef A, MatConstRef B, VecConstRef d,
                             const Eigen::SparseMatrix<double> *As = nullptr,
                             const Eigen::SparseMatrix<double> *Bs = nullptr);

    void add(const Constraint &constr);

    void add(MatConstRef C, MatConstRef D, VecConstRef h);

    void add(MatConstRef C, VecConstRef h);

    void clear();

    int dim() const;

    MatConstRef C() const;

    MatConstRef D() const;

    VecConstRef h() const;

    // Copy C, D, h without the column-major temporaries of C() and D()
    void copyTo(Eigen::MatrixXd &C, Eigen::MatrixXd &D,
                Eigen::VectorXd &h) const;

  private:
    Eigen::Matrix<double, -1, -1, Eigen::RowMajor> _C;
    Eigen::Matrix<double, -1, -1, Eigen::RowMajor> _D;
    Eigen::VectorXd _h;
    int _dim;
};

struct IterativeLQR::ValueFunction
{
    Eigen::MatrixXd S;
    Eigen::VectorXd s;

    ValueFunction(int nx);
};

struct IterativeLQR::BackwardPassResult
{
    // real input as function of state
    // (u = Lu*x + lu)
    Eigen::MatrixXd Lu;
    Eigen::VectorXd lu;

    // auxiliary input as function of state
    // (z = Lz*x + lz, where u = lc + Lc*x + Bz*z)
    Eigen::MatrixXd Lz;
    Eigen::VectorXd lz;

    // constraint-to-go size
    int nc;

    // lagrange multipliers
    Eigen::MatrixXd Gu;
    Eigen::MatrixXd Gx;
    Eigen::VectorXd glam;

    // Maps from original rows (next constraints-to-go, local equalities,
    // local bounds) to the feasible and propagated constraint bases.
    Eigen::MatrixXd feasible_map, propagated_map, infeasible_map;
    Eigen::MatrixXd next_constraint_C;

    // optimal state
    // (this is only filled at i = 0)
    Eigen::VectorXd dx;
    Eigen::VectorXd dx_lam;

    BackwardPassResult(int nx, int nu);
};

struct IterativeLQR::FeasibleConstraint
{
    MatConstRef C;
    MatConstRef D;
    VecConstRef h;
};

void set_param_inputs(
    std::shared_ptr<std::map<std::string, Eigen::MatrixXd>> params, int k,
    casadi_utils::WrappedFunction &f);

// Any NaN or Inf entry makes the (vectorized) sum non-finite; the exact
// diagnosis only runs on failure.
#define THROW_NAN(mat)                                                         \
    if (!std::isfinite((mat).sum()))                                           \
    {                                                                          \
        if ((mat).hasNaN())                                                    \
        {                                                                      \
            throw std::runtime_error("[" + std::string(__func__) +             \
                                     "] NaN value detected in " #mat);         \
        }                                                                      \
        if (!(mat).allFinite())                                                \
        {                                                                      \
            throw std::runtime_error("[" + std::string(__func__) +             \
                                     "] Inf value detected in " #mat);         \
        }                                                                      \
    }

#endif // ILQR_IMPL_H
