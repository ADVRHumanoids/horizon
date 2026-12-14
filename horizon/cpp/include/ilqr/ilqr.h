#ifndef __HORIZON__ILQR__H__
#define __HORIZON__ILQR__H__

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <array>
#include <atomic>
#include <casadi/casadi.hpp>
#include <condition_variable>
#include <set>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>

#include "function.h"
#include "horizon/profiling.h"
#include "iterate_filter.h"
#include "ocp_qp_solver.h"
#include "qp_solver.h"
#include "state_space.h"

namespace horizon
{

typedef Eigen::Ref<const Eigen::VectorXd> VecConstRef;
typedef Eigen::Ref<const Eigen::MatrixXd> MatConstRef;

/** Horizon-relative node selection, resolved when a term is installed. */
class Nodes
{
    enum class Kind
    {
        Running,
        Terminal,
        All
    };

  public:
    static Nodes running()
    {
        return Nodes(Kind::Running);
    }
    static Nodes terminal()
    {
        return Nodes(Kind::Terminal);
    }
    static Nodes all()
    {
        return Nodes(Kind::All);
    }
    std::vector<int> resolve(int N) const
    {
        if (_kind == Kind::Terminal)
        {
            return {N};
        }
        std::vector<int> indices(N + (_kind == Kind::All));
        for (int i = 0; i < static_cast<int>(indices.size()); ++i)
        {
            indices[i] = i;
        }
        return indices;
    }

  private:
    explicit Nodes(Kind kind) : _kind(kind)
    {
    }
    Kind _kind;
};

/**
 * @brief IterativeLQR implements a multiple-shooting variant of the
 * notorious ILQR algorithm, implemented following the paper
 * "A Family of Iterative Gauss-Newton Shooting Methods for Nonlinear
 * Optimal Control" by M. Giftthaler, et al., from which most of the notation
 * is taken.
 *
 * The framework supports arbitrary (differentiable) discrete time dynamics
 * systems as well as arbitrary (twice differentiable) cost functions.
 *
 * Furthermore, arbitrary (differentiable) equality constraints are treated
 * with a projection approach.
 */
class IterativeLQR
{

  public:
    /**
     *
     */
    struct ForwardPassResult;
    const ForwardPassResult &getIterationResult() const;
    /** Cumulative actual fallback counts, deduplicated by immutable identity.
     * Read after node evaluation has completed. */
    std::vector<ilqr::CompatibilityCounter> compatibilitySummary() const;

    /**
     * @brief CallbackType
     */
    typedef std::function<bool(const ForwardPassResult &res)> CallbackType;

    typedef std::variant<int, double, bool, std::string> OptionTypes;
    typedef std::map<std::string, OptionTypes> OptionDict;

    /**
     * @brief Class constructor
     * @param fdyn is a function mapping state and control to the integrated
     * state; required signature is (x, u, p) -> (f)
     * @param N is the number of shooting intervals
     */
    IterativeLQR(casadi::Function fdyn, int N, OptionDict opt = OptionDict(),
                 std::shared_ptr<const ilqr::StateSpace> space = nullptr);

    IterativeLQR(const ilqr::FunctionManager &manager,
                 const std::string &dynamics, int N,
                 OptionDict opt = OptionDict(),
                 std::shared_ptr<const ilqr::StateSpace> space = nullptr);

    void setCost(std::vector<int> indices, const ilqr::FunctionManager &manager,
                 const std::string &name);
    void setResidual(std::vector<int> indices,
                     const ilqr::FunctionManager &manager,
                     const std::string &name);
    void setConstraint(std::vector<int> indices,
                       const ilqr::FunctionManager &manager,
                       const std::string &name,
                       std::vector<Eigen::VectorXd> targets = {});

    void setCost(Nodes nodes, const ilqr::FunctionManager &manager,
                 const std::string &name)
    {
        setCost(nodes.resolve(_N), manager, name);
    }
    void setCost(Nodes nodes, const casadi::Function &function)
    {
        setCost(nodes.resolve(_N), function);
    }
    void setResidual(Nodes nodes, const ilqr::FunctionManager &manager,
                     const std::string &name)
    {
        setResidual(nodes.resolve(_N), manager, name);
    }
    void setResidual(Nodes nodes, const casadi::Function &function)
    {
        setResidual(nodes.resolve(_N), function);
    }
    void setConstraint(Nodes nodes, const ilqr::FunctionManager &manager,
                       const std::string &name)
    {
        setConstraint(nodes.resolve(_N), manager, name);
    }
    void setConstraint(Nodes nodes, const casadi::Function &function)
    {
        setConstraint(nodes.resolve(_N), function);
    }
    void setConstraint(Nodes nodes, const ilqr::FunctionManager &manager,
                       const std::string &name,
                       std::vector<Eigen::VectorXd> targets)
    {
        setConstraint(nodes.resolve(_N), manager, name, std::move(targets));
    }
    void setConstraint(Nodes nodes, const casadi::Function &function,
                       std::vector<Eigen::VectorXd> targets)
    {
        setConstraint(nodes.resolve(_N), function, std::move(targets));
    }
    void setBatchedCost(Nodes nodes, const std::string &name,
                        const ilqr::BatchedCost &batch, int tangent_offset = 0)
    {
        setBatchedCost(nodes.resolve(_N), name, batch, tangent_offset);
    }

    /** Fix node zero through equal bounds and initialize its guess. */
    void fixInitialState(const Eigen::VectorXd &x0);
    void setInputBounds(double lb, double ub)
    {
        setInputBounds(Eigen::MatrixXd::Constant(_nu, _N, lb),
                       Eigen::MatrixXd::Constant(_nu, _N, ub));
    }

    void setStateBounds(const Eigen::MatrixXd &lb, const Eigen::MatrixXd &ub);

    void setInputBounds(const Eigen::MatrixXd &lb, const Eigen::MatrixXd &ub);

    /**
     * @brief set an intermediate cost term for the k-th intermediate state,
     * as specificed by a vector of indices
     * @param indices: the nodes that the cost refers to
     * @param inter_cost: a function with required signature (x, u, p) -> (l)
     */
    void setCost(std::vector<int> indices, const casadi::Function &inter_cost);

    void setResidual(std::vector<int> indices,
                     const casadi::Function &inter_cost);

    /**
     * @brief set the final cost
     * @param final_cost: a function with required signature (x, u) -> (l),
     * evaluated with the last control argument. Only terminal state
     * derivatives are consumed; terminal control derivatives are ignored.
     */
    void setFinalCost(const casadi::Function &final_cost);

    /**
     * @brief  set an intermediate constraint term for the k-th intermediate
     * state, as specificed by a vector of indices
     * @param indices: the nodes that the cost refers to
     * @param inter_constraint: a function with required signature (x, u, p) ->
     * (h), where the constraint is h(x, u) = 0
     * @param target_values: if specified, the i-th entry is used as target
     * value for the constraint function at the indices[i]
     */
    void setConstraint(std::vector<int> indices,
                       const casadi::Function &inter_constraint,
                       std::vector<Eigen::VectorXd> target_values =
                           std::vector<Eigen::VectorXd>());

    void setFinalConstraint(const casadi::Function &final_constraint);

    /**
     * @brief set an inequality constraint lb <= h(x, u, p) <= ub. With
     * ilqr.step_solver = hpipm it may act on any nodes: its rows enter the
     * structured QP of every step (see setInequalitySoftness for slack
     * rows). Otherwise on node 0 or node 1 only (indices {0} or {1}). Inequalities are rows of a QP (option
     * "ilqr.initial_state_qp" names its backend): with a free initial state
     * the QP is over dx0, and du0, dx1 follow from the policy of node 0;
     * with a fixed initial state it is over du0 (the first input), and dx1
     * follows from the dynamics. The finite input bounds of node 0 are QP
     * rows as well. The problem's equality constraints, costs and bounds are
     * unchanged. Inequalities enter the line search as an L1 violation like
     * the equalities do.
     */
    void setInequalityConstraint(std::vector<int> indices,
                                 const casadi::Function &constraint,
                                 const Eigen::VectorXd &lb,
                                 const Eigen::VectorXd &ub);

    /** The same for a managed (native) function of the manager. */
    void setInequalityConstraint(std::vector<int> indices,
                                 const ilqr::FunctionManager &manager,
                                 const std::string &name,
                                 const Eigen::VectorXd &lb,
                                 const Eigen::VectorXd &ub);

    /**
     * @brief Make the rows of an inequality soft (ilqr.step_solver = hpipm):
     * violations v >= 0 cost l1 v + l2 v^2 / 2, at the scale of the other
     * costs of the node (1/N on intermediate nodes), and are not part of
     * the constraint violation. l1 above the rows' multipliers makes the
     * penalty exact. Zero for both makes the rows hard again.
     */
    void setInequalitySoftness(const std::string &name, double l1, double l2);

    /** Statistics of the structured QPs (ilqr.step_solver = hpipm),
     * accumulated over the iterations of the last solve(). */
    struct OcpQpInfo
    {
        std::string backend;
        int calls = 0;       // QPs solved (successfully or not)
        int failures = 0;    // QPs whose solution was not usable
        int iterations = 0;  // interior-point iterations, summed
        int max_iterations = 0;  // of a single QP
        int rows = 0;        // inequality rows (general and box) of the last QP
        int active_rows = 0; // of them binding at its solution
        int elastic = 0;     // steps from the elastic retry (hard rows relaxed)
        double seconds = 0;  // time in the backend, summed
        // of which: workspace allocation, copy in, interior point, copy out
        double seconds_allocate = 0, seconds_fill = 0, seconds_ipm = 0,
               seconds_extract = 0;
        int allocations = 0; // QPs whose dimensions changed
        std::string last_status;
    };
    const OcpQpInfo &ocpQpInfo() const
    {
        return _ocp_qp_info;
    }

    /** Accumulated over the iterations of the last solve(). */
    struct InitialStateQpInfo
    {
        std::string backend;      // empty: the KKT solve of equalities
        int calls = 0;            // QPs solved (successfully or not)
        int failures = 0;         // QPs not solved: that step fell back to the KKT solve
        int iterations = 0;       // backend iterations, summed
        int rows = 0;             // constraint rows of the last QP
        int active_rows = 0;      // inequality rows binding at its solution
        double seconds = 0;       // time in the backend, summed
        std::string last_status;
    };
    const InitialStateQpInfo &initialStateQpInfo() const
    {
        return _qp_info;
    }

    /**
     * @brief Set the state-Hessian regularization at run time, as the options
     * ilqr.hxx_reg and ilqr.hxx_reg_base do at construction: the current value,
     * its floor (it still grows on rejected steps and shrinks back to the
     * floor) and the value real-time iterations restart from. Non-negative.
     */
    void setStateRegularization(double value);
    /// The current, adaptive state-Hessian regularization.
    double stateRegularization() const
    {
        return _hxx_reg;
    }

    void setIndices(const std::string &f_name, const std::vector<int> &indices);

    void setIndices(const std::string &f_name, Nodes nodes)
    {
        setIndices(f_name, nodes.resolve(_N));
    }

    void updateIndices();

    void printState() const;

    void setParameterValue(const std::string &pname,
                           const Eigen::MatrixXd &value,
                           const std::vector<int> &indices = {});

    /** Set only the node-zero initial guess; use fixInitialState for bounds. */
    void setInitialState(const Eigen::VectorXd &x0);

    void setStateInitialGuess(const Eigen::MatrixXd &x0);

    void setInputInitialGuess(const Eigen::MatrixXd &u0);

    void setIterationCallback(const CallbackType &cb);

    /** Register a cloned horizon-wide evaluator. Setup operation; the batch
     * must cover the nodes on which its associated functions are installed. */
    void addEvaluationBatch(const ilqr::EvaluationBatch &batch);
    /** State-only Gauss-Newton contribution in a contiguous tangent block.
     * The prototype is cloned; node cost objects share that solver-owned clone.
     */
    void setBatchedCost(std::vector<int> indices, const std::string &name,
                        const ilqr::BatchedCost &batch, int tangent_offset = 0);
    /** Batched state-only inequality rows lb <= g(x) <= ub on the given
     * nodes (upper bounds infinite), with tangent Jacobians in a contiguous
     * block: rows of the structured QP (ilqr.step_solver = hpipm), screened
     * like setInequalityConstraint's and made soft by setInequalitySoftness.
     * The prototype is cloned; its Jacobian threshold is set from the
     * bounds and ilqr.hpipm.screening.
     */
    void setBatchedInequality(std::vector<int> indices, const std::string &name,
                              const ilqr::BatchedConstraint &batch,
                              const Eigen::VectorXd &lb,
                              const Eigen::VectorXd &ub,
                              int tangent_offset = 0);

    bool solve(int max_iter);

    const Eigen::MatrixXd &getStateTrajectory() const;

    const Eigen::MatrixXd &getInputTrajectory() const;

    Eigen::MatrixXd
    getParameterValue(const std::string &pname,
                      const std::vector<int> &indices = {}) const;

    // Timings of the last solve() only; each solve() clears them.
    const utils::ProfilingInfo &getProfilingInfo() const;

    // Forward-pass results of the last solve() only; each solve() clears them.
    const std::vector<ForwardPassResult> &getIterationHistory() const;

    const std::map<std::string, Eigen::MatrixXd> &getConstraintsValues() const;

    const std::map<std::string, Eigen::VectorXd> &getCostsValues() const;

    VecConstRef state(int i) const;

    VecConstRef input(int i) const;

    MatConstRef gain(int i) const;

    ~IterativeLQR();

    struct ForwardPassResult
    {
        Eigen::MatrixXd xtrj;
        Eigen::MatrixXd utrj;
        double damping = 0;
        double predicted_reduction = 0, actual_reduction = 0,
               model_agreement = 0;
        double stationarity = std::numeric_limits<double>::infinity();
        int trial_count = 0, direction_solves = 0;
        int derivative_evaluations = 0, value_evaluations = 0;
        bool used_correction = false, used_restoration = false;
        // Collision step control: the step limit of this iteration (inf
        // when off or not binding), where it binds (node, cost, item), and
        // the trials rejected because a distance fell below its bound.
        double collision_alpha_max = std::numeric_limits<double>::infinity();
        int collision_node = -1, collision_query = -1;
        std::string collision_cost;
        int collision_rejections = 0;
        // Augmented Lagrangian state at the linearization point: the inner
        // tolerances (feasibility eta, stationarity omega) and whether the
        // inner problem counts as converged (the outer update's gate).
        double auglag_eta = 0, auglag_omega = 0;
        bool auglag_inner = false;
        std::string acceptance_reason;
        double hxx_reg;
        double rho;
        double alpha;
        double cost;
        double bound_violation;
        double merit;
        double armijo_merit;
        double mu_f;
        double mu_c;
        double mu_b;
        double f_der;
        double merit_der;
        double step_length;
        double constraint_violation;
        double defect_norm;
        int iter;
        bool accepted;

        Eigen::VectorXd constraint_values;
        Eigen::MatrixXd defect_values;

        ForwardPassResult(int nx, int nu, int N);

        void print(int N = 1) const;
    };

  protected:
  private:
    friend struct IterativeLQRTestAccess;

    static constexpr double inf = std::numeric_limits<double>::infinity();

    struct ConstrainedDynamics;
    struct ConstrainedCost;
    struct FeasibleConstraint;
    struct Dynamics;
    struct Constraint;
    struct IntermediateCost;
    struct ConstraintEntity;
    struct CostEntityBase;
    struct BoundAuglagCostEntity;
    struct IntermediateCostEntity;
    struct IntermediateResidualEntity;
    struct ManagedCostEntity;
    struct FunctionWorkspace;
    struct Temporaries;
    struct ConstraintToGo;
    struct BackwardPassResult;
    struct ValueFunction;

    typedef std::tuple<int, ConstrainedDynamics, ConstrainedCost>
        HandleConstraintsRetType;

    typedef std::shared_ptr<std::map<std::string, Eigen::MatrixXd>>
        ParameterMapPtr;

    typedef std::map<std::string, std::shared_ptr<CostEntityBase>> CostPtrMap;

    typedef std::map<std::string, std::shared_ptr<ConstraintEntity>>
        ConstraintPtrMap;

    void init_thread_pool(int pool_size);

    void add_param_to_map(const casadi::Function &f);
    void add_param_to_map(const ilqr::FunctionSpec &f);
    void setManagedCost(std::vector<int> indices,
                        const ilqr::FunctionSpec &spec, const std::string &name,
                        bool residual);
    void validateIndices(const std::vector<int> &indices) const;
    void stateEquality(int k, Eigen::MatrixXd &C, Eigen::VectorXd &h) const;

    void linearize_quadratize();
    void prepareEvaluationBatches(const Eigen::MatrixXd &states,
                                  const Eigen::MatrixXd &controls,
                                  bool derivatives);
    std::vector<std::unique_ptr<ilqr::EvaluationBatch>> _evaluation_batches;
    struct BatchedCostRegistration
    {
        std::shared_ptr<ilqr::BatchedCost> batch;
        std::string name;
        std::vector<int> indices;
        Eigen::MatrixXd selected_states;
        bool full_horizon = false;
        int offset = 0; // tangent offset of the cost's configuration block
    };
    // Collision step control (ilqr.collision_step_tau > 0): the step limit
    // over every batched cost along (_dx), and the trial check.
    ilqr::BatchedCost::StepLimit collision_step_limit(std::string &cost);
    bool collision_step_admissible(const Eigen::MatrixXd &xtrj);
    const Eigen::MatrixXd &batched_states(BatchedCostRegistration &reg,
                                          const Eigen::MatrixXd &states);
    std::vector<BatchedCostRegistration> _batched_costs;
    struct BatchedInequality
    {
        std::shared_ptr<ilqr::BatchedConstraint> batch;
        std::string name;
        std::vector<int> indices, node_to_batch;
        Eigen::VectorXd lb, ub;
        int offset = 0;
        double soft_l1 = 0, soft_l2 = 0;
        // the states of the last prepare, to skip repeated ones
        Eigen::MatrixXd selected, prepared;
        bool valid = false, derivatives = false;
        bool soft() const
        {
            return soft_l1 > 0 || soft_l2 > 0;
        }
    };
    std::vector<BatchedInequality> _batched_ineq;
    // Values (and with derivatives the screened Jacobians) at states; no-op
    // when already prepared there.
    void prepare_batched_inequalities(const Eigen::MatrixXd &states,
                                      bool derivatives);

    void linearize_quadratize_inner(int i);

    void linearize_quadratize_mt();

    // Run task(i) for every intermediate node i in [0, N) on the thread
    // pool; the calling thread takes the remainder nodes, then main_tail.
    // Without a pool, runs serially. Rethrows the first worker exception.
    void parallel_for_nodes(const std::function<void(int)> &task,
                            const std::function<void()> &main_tail = {});

    void linearize_quadratize_thread_main(int istart, int iend);

    void report_result(const ForwardPassResult &fpres);

    void backward_pass();
    // One backward pass; false if the Hessian was indefinite and the
    // regularization was increased (retry).
    bool backward_pass_attempt();

    void backward_pass_iter(int i);

    void kkt_solve();

    // Step and multipliers from the structured QP (ilqr.step_solver = hpipm),
    // written like kkt_solve; false if no usable QP solution was found even
    // with increased regularization.
    bool ocp_qp_solve();
    bool ocp_qp_attempt(bool elastic);
    // Equality elimination (ilqr.hpipm.eliminate): the constraint-to-go
    // strategy of the Riccati pass applied to the QP's equality rows, so
    // that HPIPM sees none. Builds _ocp_qp_reduced from _ocp_qp; false when
    // there is nothing to eliminate.
    bool ocp_qp_eliminate();
    // The reduced solution and multipliers in the layout of _ocp_qp.
    void ocp_qp_recover(const ilqr::OcpQpResult &reduced,
                        ilqr::OcpQpResult &full);
    bool has_inequality_rows() const;
    bool hpipm_step() const
    {
        return _ocp_qp_solver != nullptr;
    }

    void optimize_initial_state();

    // Initial-state step as a QP over dx with the hard bounds and
    // inequalities of node 0; false (and nothing written) if the backend
    // does not solve it.
    bool solve_initial_state_qp(const Eigen::MatrixXd &S,
                                const Eigen::VectorXd &s,
                                const Eigen::MatrixXd &C,
                                const Eigen::VectorXd &h, Eigen::VectorXd &dx,
                                Eigen::VectorXd &lam);

    // With a fixed initial state: the step of node 0's input as a QP over
    // du0 with node 0's feasible equalities, input bounds and the
    // inequalities of nodes 0 and 1. On success it rewrites lu and glam of
    // node 0, so that Lu dx0 + lu is the QP solution.
    bool solve_first_input_qp(const FeasibleConstraint &constr);

    // True if node 0 has finite input bounds or inequalities exist (the
    // fixed-initial-state input QP has something to do).
    bool has_first_input_inequalities() const;

    // Inequality rows lo <= A z <= up of the QP over z, given the affine
    // maps dx0 = Mx z + mx, du0 = Mu z + mu, dx1 = M1 z + m1: the input
    // bounds of node 0, then the inequalities of node 0 and of node 1.
    void inequality_rows(const Eigen::MatrixXd &Mx, const Eigen::VectorXd &mx,
                         const Eigen::MatrixXd &Mu, const Eigen::VectorXd &mu,
                         const Eigen::MatrixXd &M1, const Eigen::VectorXd &m1,
                         Eigen::MatrixXd &A, Eigen::VectorXd &lo,
                         Eigen::VectorXd &up);

    // Runs the backend and keeps the statistics; the first neq rows are
    // equalities. False if the backend does not solve the QP.
    bool run_qp(const ilqr::QpProblem &qp, int neq, ilqr::QpResult &res);

    // A constraint evaluator with its derivative functions and parameters.
    std::shared_ptr<ConstraintEntity>
    make_constraint_entity(const casadi::Function &constraint);
    std::shared_ptr<ConstraintEntity>
    make_managed_constraint_entity(const ilqr::FunctionManager &manager,
                                   const std::string &name);
    void registerInequality(const std::string &name,
                            std::shared_ptr<ConstraintEntity> entity,
                            std::vector<int> indices,
                            const Eigen::VectorXd &lb,
                            const Eigen::VectorXd &ub);

    // L1 violation of the hard inequalities (nodes 0 and 1, or all nodes
    // with ilqr.step_solver = hpipm, which also adds the inequality bounds).
    double compute_inequality_violation(const Eigen::MatrixXd &xtrj,
                                        const Eigen::MatrixXd &utrj);

    // Returns false when the limit is reached in RTI mode (where it restarts
    // the regularization instead of throwing).
    bool increase_regularization();

    void reduce_regularization();

    FeasibleConstraint handle_constraints(int i);

    void add_bound_constraint(int k);
    void add_constraint_gn(int k, Eigen::MatrixXd &Hxx, Eigen::MatrixXd *Huu,
                           Eigen::MatrixXd *Hux, Eigen::VectorXd &hx,
                           Eigen::VectorXd *hu) const;

    bool auglag_update();
    bool auglag_inner_converged() const;
    bool auglag_dual_converged() const;

    double compute_merit_value(double mu_f, double mu_c, double cost,
                               double defect_norm, double constr_viol);

    double compute_merit_slope(double cost_slope, double mu_f, double mu_c,
                               double defect_norm, double constr_viol);

    double compute_cost_slope();

    std::pair<double, double> compute_merit_weights(double cost_der,
                                                    double defect_norm,
                                                    double constr_viol);

    double compute_cost(const Eigen::MatrixXd &xtrj,
                        const Eigen::MatrixXd &utrj);

    double compute_bound_penalty(const Eigen::MatrixXd &xtrj,
                                 const Eigen::MatrixXd &utrj);

    double compute_constr(const Eigen::MatrixXd &xtrj,
                          const Eigen::MatrixXd &utrj);

    double compute_defect(const Eigen::MatrixXd &xtrj,
                          const Eigen::MatrixXd &utrj);

    bool forward_pass(double alpha);

    bool line_search(int iter);

    // Second-order correction of a rejected full step (Nocedal & Wright,
    // Sec. 18.3): re-solve the LQ subproblem with the residuals
    // c(z) + c(z + p) and test z (+) p_soc against the same Armijo condition.
    // Tried only when the trial cost alone passes the Armijo test, i.e. when
    // removing the infeasibility could make the step acceptable.
    // On acceptance _fp_res holds the corrected trial and _dx/_du the
    // corrected step; otherwise the step and multipliers are restored.
    bool second_order_correction(double merit, double merit_der, double mu_f,
                                 double mu_c,
                                 const std::vector<Eigen::VectorXd> &h_lin,
                                 const std::vector<Eigen::VectorXd> &d_lin);
    struct GlobalizationModel;
    void prepareGlobalization();
    bool globalizationStep();
    bool restoreFeasibility();
    Eigen::VectorXd globalizationResidual(const Eigen::MatrixXd &,
                                          const Eigen::MatrixXd &);
    Eigen::VectorXd feasibilityStep(const GlobalizationModel &,
                                    const Eigen::VectorXd &, bool correction);
    void evaluateGlobalizationTrial(const Eigen::VectorXd &step);
    void restoreGlobalizationBaseline();
    void increaseGlobalizationDamping();

    void reset_iterate_filter();

    bool should_stop();


    bool fixed_initial_state();

    enum DecompositionType
    {
        Ldlt,
        Qr,
        Lu,
        Cod,
        Svd,
        ReducedHessian
    };

    static DecompositionType str_to_decomp_type(const std::string &dt_str);

    bool _verbose;
    bool _log;
    bool _rti;

    const std::shared_ptr<const ilqr::StateSpace> _space;
    const int _ns; // state storage dimension
    const int _nx; // tangent dimension
    const int _nu;
    const int _N;

    std::string _globalization = "legacy";
    std::string _compatibility_diagnostics = "once";
    std::map<std::pair<const void *, ilqr::CompatibilityKind>, bool>
        _reported_compatibility;
    void reportCompatibility();
    double _damping = 1e-3, _stationarity_threshold = 1e-6;
    double _filter_violation_limit = 0;
    double _global_mu = 0;
    double _global_inner_stationarity = 0;
    std::vector<std::pair<double, double>> _global_filter;
    std::unique_ptr<GlobalizationModel> _global_model;
    Eigen::MatrixXd _global_xdiag, _global_udiag;
    double _step_length;
    double _bound_multiplier_max = 0;
    double _rho_base;
    double _rho;
    double _rho_growth_factor;
    double _rho_max;
    double _auglag_progress_ratio;
    double _auglag_inner_tolerance;
    // LANCELOT-style outer tolerances (Nocedal & Wright, Alg. 17.4): the
    // subproblem feasibility (eta) and relative stationarity (omega) needed
    // before a dual update, tightened as the outer iterations succeed.
    bool _auglag_adaptive = true;
    double _auglag_eta = 0, _auglag_omega = 0;
    void auglag_reset_tolerances();
    // lam = P(lam + rho * c) at the current iterate, also stored as the
    // reported bound multipliers.
    void auglag_update_multipliers();
    double _auglag_previous_violation;
    double _hxx_reg;
    double _hxx_reg_base;
    double _hxx_reg_initial = 0;  // restart value in real-time iteration
    double _hxx_reg_growth_factor;
    double _huu_reg;
    double _kkt_reg;
    double _line_search_accept_ratio;
    double _alpha_min;
    double _collision_step_tau = 0, _collision_step_allowance = .005;
    int _slope_check = 0; // debug: finite-difference check of the slopes
    double _svd_threshold;
    double _constraint_violation_threshold;
    double _defect_norm_threshold;
    double _merit_der_threshold;
    double _step_length_threshold;
    bool _enable_line_search;
    // Without line search: judge the full step by its actual vs predicted
    // merit reduction (reject increases, adapt the regularization).
    bool _step_check;
    bool _enable_auglag;
    bool _use_kkt_solver;

    bool _closed_loop_forward_pass;
    std::string _codegen_workdir;
    bool _codegen_enabled;
    DecompositionType _kkt_decomp_type;
    DecompositionType _constr_decomp_type;

    ParameterMapPtr _param_map;
    CostPtrMap _cost_map;
    ConstraintPtrMap _constr_map;

    // Inequalities: rows of the initial-state or the first-input QP (nodes
    // 0 and 1), or of the structured QP (all nodes, step solver hpipm).
    struct InequalityEntry
    {
        std::shared_ptr<ConstraintEntity> entity;
        Eigen::VectorXd lb, ub;
        std::vector<int> nodes;
        double soft_l1 = 0, soft_l2 = 0;
        bool soft() const
        {
            return soft_l1 > 0 || soft_l2 > 0;
        }
    };
    std::map<std::string, InequalityEntry> _ineq_map;
    // per node, built by updateIndices: hard rows, and soft rows with their
    // weights, bounds stacked like the rows
    std::vector<std::unique_ptr<Constraint>> _inequality, _soft_inequality;
    std::vector<Eigen::VectorXd> _ineq_lb, _ineq_ub;
    std::vector<Eigen::VectorXd> _soft_lb, _soft_ub, _soft_l1, _soft_l2;
    // structured-QP step (ilqr.step_solver = hpipm)
    std::unique_ptr<ilqr::OcpQpSolver> _ocp_qp_solver;
    ilqr::OcpQp _ocp_qp;
    // Per stage of the equality elimination. Rows of the stage, in order:
    // the incoming rows (state rows of the next stage, through the
    // dynamics), its equality general rows, its equality input boxes; as
    // C dx + D du = e.
    struct OcpQpElimination
    {
        Eigen::MatrixXd C, D;
        Eigen::VectorXd e;
        int n_in = 0, n_eq_rows = 0;
        std::vector<int> eq_boxes;  // positions in idxbu
        std::vector<int> pruned;    // rows without input (go back as they are)
        std::vector<int> decomposed; // the others
        Eigen::MatrixXd Q;          // of the decomposed rows' input block
        int rank = 0;
        Eigen::MatrixXd Df;         // rank x nu, full row rank
        Eigen::MatrixXd CfT;        // C of the eliminated rows, transposed
        // rows sent to the previous stage (node 0: eliminated in its state),
        // state rows in dx of this stage; source: pruned row index, or
        // -1 - j for column j of the null part of Q
        Eigen::MatrixXd Cout;
        Eigen::VectorXd eout;
        std::vector<int> out_source;
        // dx = Tx v + px, du = Ku v + ku + Z w
        Eigen::MatrixXd Tx, Ku, Z;
        Eigen::VectorXd px, ku;
        bool identity_x = true;
        std::vector<int> w_of_u;  // input -> free input index, or -1
        std::vector<int> x_rows;  // idxbx positions turned into general rows
        std::vector<int> u_rows;  // idxbu positions turned into general rows
        std::vector<int> u_boxes; // idxbu positions kept as boxes
        // scratch, kept between iterations (the sizes mostly repeat)
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr, qr_x;
        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod;
        std::vector<int> basic, free, basic_x, free_x, source, keep;
        Eigen::MatrixXd Cd, Dd, G, Kx, Cb, Qx, Gx, ZB, GB;
        Eigen::MatrixXd QT, RKu, ST, KST, RZ;
        Eigen::VectorXd ed, kk, eb, residual, qr_work, qx, ru, shift;
        Eigen::VectorXd g, muF, mu_dec, lambda, back;
    };
    std::vector<OcpQpElimination> _ocp_qp_elim;
    ilqr::OcpQp _ocp_qp_reduced;
    ilqr::OcpQpResult _ocp_qp_result, _ocp_qp_reduced_result;
    bool _ocp_qp_eliminate = true;
    std::vector<int> _ocp_qp_neq_rows; // equality general rows per stage
    OcpQpInfo _ocp_qp_info;
    // hard and soft inequality rows with more slack are left out of the QP
    double _ocp_qp_screening = std::numeric_limits<double>::infinity();
    // L1 weight of the elastic retry (0: none) and the violation the last
    // elastic step leaves, which its merit slope does not credit
    double _ocp_qp_elastic = 100, _elastic_residual = 0;
    // line search ceiling on violation + defect: max(10 h0, the option
    // ilqr.hpipm.violation_limit) with h0 at the start of solve()
    double _ocp_qp_violation_limit = .2, _ocp_qp_violation_ceiling = 0;
    // per node: the rows kept, the coordinates bounded by boxes
    std::vector<std::vector<int>> _ocp_qp_kept_hard, _ocp_qp_kept_soft,
        _ocp_qp_box_coordinates;
    // predicted change of the soft-row penalty along the full step of the
    // last QP (part of the cost slope)
    double _soft_penalty_change = 0;
    Eigen::VectorXd _node_soft_penalty, _node_ineq_violation;
    // soft-row penalty of a trajectory, at the cost scale (part of the cost)
    double compute_soft_penalty(const Eigen::MatrixXd &xtrj,
                                const Eigen::MatrixXd &utrj);
    std::unique_ptr<ilqr::QpSolver> _qp_solver;
    double _qp_regularization = 1e-9;
    InitialStateQpInfo _qp_info;

    std::vector<std::shared_ptr<BoundAuglagCostEntity>> _auglag_cost;
    std::vector<IntermediateCost> _cost;
    std::vector<Constraint> _constraint;
    Eigen::MatrixXd _x_lb, _x_ub;
    Eigen::MatrixXd _u_lb, _u_ub;
    std::vector<ValueFunction> _value;
    std::vector<Dynamics> _dyn;
    std::vector<std::shared_ptr<ilqr::EvaluationContext>> _evaluation_contexts;

    std::vector<BackwardPassResult> _bp_res;
    std::unique_ptr<ConstraintToGo> _constraint_to_go;
    std::unique_ptr<ForwardPassResult> _fp_res;
    int _fp_accepted;

    std::vector<Eigen::Triplet<double>> _kkt_triplets;
    Eigen::SparseMatrix<double> _kkt_mat;
    Eigen::VectorXd _kkt_rhs;
    Eigen::SparseLU<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>>
        _kkt_lu_solver;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                          Eigen::COLAMDOrdering<int>>
        _kkt_ldlt_solver;

    IterateFilter _it_filt;
    bool _use_it_filter;
    bool _soc_enabled = false;

    // ilqr.sparse_dynamics: in the backward pass, multiply the dynamics
    // Jacobians A, B as sparse matrices when at most a quarter of their
    // entries are nonzero (exact zeros, detected per node and iteration).
    // Multibody integrators give e.g. A = [Jq dt*Jv; 0 I], mostly identity
    // blocks, and B with zero force columns. Same result up to rounding.
    bool _sparse_dynamics = false;
    void prepare_sparse_dynamics(int i);

    // ilqr.constraint_gn_weight = rho > 0 adds the Gauss-Newton Hessian of
    // the augmented-Lagrangian term rho/2 |h|^2 of every equality constraint
    // C dx + D du + h to its node's Hessian: rho [C D]'[C D]. With
    // ilqr.constraint_gn_gradient, also its gradient rho [C D]' h. The
    // objective and merit are unchanged.
    double _constraint_gn_weight = 0.;
    bool _constraint_gn_gradient = false;

    // ilqr.merit_weights = "node": the L1 merit weighs each node's
    // constraints by twice its own multiplier norm (floored at 1% of the
    // largest), instead of the horizon-wide maximum ("global"). Filled by
    // compute_merit_weights; empty for "global".
    bool _node_merit_weights = false;
    Eigen::VectorXd _merit_node_weights;
    double node_constraint_penalty(const Eigen::VectorXd &node_l1,
                                   double mu_c, double constr_viol) const;

    // ilqr.exact_residual_hessian: residuals whose Gauss-Newton blocks get
    // the dropped curvature sum_i r_i hess(r_i), with the resulting residual
    // Hessian projected onto the PSD cone. true selects every residual whose
    // native function provides weighted Hessians; a comma-separated string
    // names residuals, which must provide them.
    bool _exact_residual_all = false;
    std::set<std::string> _exact_residual_names;

    Eigen::MatrixXd _xtrj;
    Eigen::MatrixXd _utrj;
    // Multipliers in original constraint row order, including terminal rows.
    std::vector<Eigen::VectorXd> _lam_g;
    // Column k multiplies A_k dx_k + B_k du_k + d_k - dx_{k+1}.
    Eigen::MatrixXd _lam_x;

    Eigen::MatrixXd _lam_bound_x;
    Eigen::MatrixXd _lam_bound_u;

    Eigen::MatrixXd _dx, _du;

    std::vector<Temporaries> _tmp;

    std::vector<std::thread> _th_pool;
    std::condition_variable _th_work_avail_cond;
    std::mutex _th_work_avail_mtx;
    std::condition_variable _th_work_done_cond;
    std::mutex _th_work_done_mtx;
    int _th_done_flag;
    int _th_work_available_flag;
    std::atomic<bool> _th_exit;
    std::exception_ptr _th_exception;
    std::function<void(int)> _th_task;
    std::vector<double> _node_cost;
    std::mutex _prof_mutex;

    CallbackType _iter_cb;
    utils::ProfilingInfo _prof_info;

    std::vector<ForwardPassResult> _fp_res_history;

    std::map<std::string, Eigen::MatrixXd> _constr_values;
    std::map<std::string, Eigen::VectorXd> _cost_values;
};

} // namespace horizon

#endif
