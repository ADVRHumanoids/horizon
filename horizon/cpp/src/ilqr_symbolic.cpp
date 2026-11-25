#include "ilqr/casadi_function.h"
#include "horizon/finite.h"
#include "ilqr/state_space.h"
#include <array>
#include <atomic>
#include <set>

namespace horizon::ilqr
{
namespace
{
struct Operation
{
    std::shared_ptr<const Function> function;
    std::vector<int> inputs;
    bool native = false;
};

// Pure selection/concatenation needs no numerical CasADi operation. Prove
// this symbolically at setup; never infer it from sampled derivatives.
bool selection(const casadi::MX &expression,
               const std::vector<casadi::MX> &symbols,
               const std::vector<int> &indices, std::vector<int> &selected)
{
    const auto input = casadi::MX::vertcat(symbols);
    const auto J = casadi::MX::jacobian(expression, input);
    if (casadi::MX::depends_on(J, input))
    {
        return false;
    }
    const auto offset = casadi::MX::substitute(
        expression, input, casadi::MX::zeros(input.size1()));
    if (!casadi::MX::symvar(offset).empty() || !casadi::MX::symvar(J).empty())
    {
        return false;
    }
    const auto zero = casadi::MX::evalf(offset);
    if (!zero.is_zero())
    {
        return false;
    }
    const auto jac = casadi::MX::evalf(J);
    const auto sp = jac.sparsity();
    std::vector<int> columns(expression.size1(), -1);
    const auto nonzeros = jac.nonzeros();
    for (int c = 0; c < sp.size2(); ++c)
    {
        for (auto k = sp.colind(c); k < sp.colind(c + 1); ++k)
        {
            if (nonzeros[k] == 0)
            {
                continue;
            }
            const int r = sp.row(k);
            if (nonzeros[k] != 1 || columns[r] != -1)
            {
                return false;
            }
            columns[r] = c;
        }
    }
    for (int col : columns)
    {
        if (col < 0)
        {
            return false;
        }
    }
    for (int col : columns)
    {
        selected.push_back(indices[col]);
    }
    return true;
}

// Row-wise variant of selection(): the graph value read by each row that is a
// pure selection, or -1 for rows that need a numerical CasADi operation.
std::vector<int> selectedRows(const casadi::MX &expression,
                              const std::vector<casadi::MX> &symbols,
                              const std::vector<int> &indices)
{
    std::vector<int> rows(expression.size1(), -1);
    const auto input = casadi::MX::vertcat(symbols);
    const auto zero = casadi::MX::zeros(input.size1());
    const auto J = casadi::MX::jacobian(expression, input);
    // Rows with input-independent Jacobians are exactly affine: their value
    // at zero input gives the numeric slope and offset.
    const auto slopes = casadi::MX::substitute(J, input, zero);
    const auto offset = casadi::MX::substitute(expression, input, zero);
    if (!casadi::MX::symvar(slopes).empty() ||
        !casadi::MX::symvar(offset).empty())
    {
        return rows;
    }
    const auto jac = casadi::MX::evalf(slopes);
    const auto off = casadi::MX::evalf(offset);
    const auto structure = casadi::MX::jacobian_sparsity(J, input);
    const auto sp = jac.sparsity();
    const auto nonzeros = jac.nonzeros();
    std::vector<int> column(expression.size1(), -1);
    std::vector<bool> valid(expression.size1(), true);
    for (casadi_int c = 0; c < sp.size2(); ++c)
    {
        for (auto k = sp.colind(c); k < sp.colind(c + 1); ++k)
        {
            const auto r = sp.row(k);
            if (nonzeros[k] == 0)
            {
                continue;
            }
            valid[r] = valid[r] && nonzeros[k] == 1 && column[r] == -1;
            column[r] = int(c);
        }
    }
    // Rows of the Jacobian sparsity index the column-major entries of J; any
    // dependence of a slope on the input disqualifies its row.
    const auto m = expression.size1();
    for (casadi_int k = 0; k < structure.nnz(); ++k)
    {
        valid[structure.row(k) % m] = false;
    }
    for (casadi_int r = 0; r < m; ++r)
    {
        if (valid[r] && column[r] >= 0 && double(off(r)) == 0)
        {
            rows[r] = indices[column[r]];
        }
    }
    return rows;
}

Operation symbolicOperation(const std::string &name,
                            const casadi::MX &expression,
                            const std::vector<casadi::MX> &symbols,
                            const std::vector<int> &indices, bool exact)
{
    const auto needed = casadi::MX::symvar(expression);
    std::vector<casadi::MX> inputs;
    std::vector<int> selected;
    std::size_t offset = 0;
    for (const auto &symbol : symbols)
    {
        bool used = false;
        for (const auto &dependency : needed)
        {
            if (casadi::MX::is_equal(symbol, dependency))
            {
                used = true;
                break;
            }
        }
        if (used)
        {
            inputs.push_back(symbol);
            selected.insert(selected.end(), indices.begin() + offset,
                            indices.begin() + offset + symbol.size1());
        }
        offset += symbol.size1();
    }
    // Keep one declared input for constant maps: Function dimensions are
    // positive, and CasADi supplies its structurally zero derivative.
    if (inputs.empty())
    {
        inputs.push_back(symbols.front());
        selected.assign(indices.begin(),
                        indices.begin() + symbols.front().size1());
    }
    return {std::make_shared<CasadiFunction>(
                casadi::Function(name, inputs, {expression}), exact),
            std::move(selected)};
}

// A numerical tape: all native workspaces are cloned, and symbolic segments
// contain only pure CasADi. Shared calls are evaluated once per forward sweep.
bool matchingComponent(const StateSpace &space, const StateSpace &input_space,
                       const std::vector<int> &indices, int begin,
                       int storage_offset, int tangent_offset,
                       int &matched_tangent_offset)
{
    if (&space == &input_space &&
        begin + space.stateSize() <= int(indices.size()))
    {
        bool matches = true;
        for (int i = 0; i < space.stateSize(); ++i)
        {
            matches = matches && indices[begin + i] == storage_offset + i;
        }
        if (matches)
        {
            matched_tangent_offset = tangent_offset;
            return true;
        }
    }
    if (const auto *product = dynamic_cast<const ProductSpace *>(&space))
    {
        for (const auto &component : product->components())
        {
            if (matchingComponent(*component, input_space, indices, begin,
                                  storage_offset, tangent_offset,
                                  matched_tangent_offset))
            {
                return true;
            }
            storage_offset += component->stateSize();
            tangent_offset += component->tangentSize();
        }
    }
    return false;
}

int euclideanDirection(const StateSpace &space, int index, int storage_offset,
                       int tangent_offset)
{
    if (index < storage_offset || index >= storage_offset + space.stateSize())
    {
        return -2;
    }
    if (dynamic_cast<const EuclideanSpace *>(&space))
    {
        return tangent_offset + index - storage_offset;
    }
    if (const auto *product = dynamic_cast<const ProductSpace *>(&space))
    {
        for (const auto &component : product->components())
        {
            if (index >= storage_offset &&
                index < storage_offset + component->stateSize())
            {
                return euclideanDirection(*component, index, storage_offset,
                                          tangent_offset);
            }
            storage_offset += component->stateSize();
            tangent_offset += component->tangentSize();
        }
    }
    return -2;
}

// Maps each tangent column of a native call's local input space to a stage
// direction (directions[j] >= 0), to the graph value whose directional row it
// reads (chained[j] >= 0, Euclidean components only), or to nothing (both -1:
// the input does not structurally depend on the stage state or controls).
bool nativeDirections(const StateSpace &input_space, const StateSpace &state,
                      int control_size, int graph_inputs,
                      const std::vector<bool> &dependent,
                      const std::vector<int> &indices, int &cursor,
                      std::vector<int> &directions, std::vector<int> &chained)
{
    if (const auto *product = dynamic_cast<const ProductSpace *>(&input_space))
    {
        for (const auto &component : product->components())
        {
            if (!nativeDirections(*component, state, control_size, graph_inputs,
                                  dependent, indices, cursor, directions,
                                  chained))
            {
                return false;
            }
        }
        return true;
    }
    const int size = input_space.stateSize();
    if (cursor + size > int(indices.size()))
    {
        return false;
    }
    const int ns = state.stateSize();
    if (dynamic_cast<const EuclideanSpace *>(&input_space))
    {
        for (int i = 0; i < size; ++i)
        {
            const int index = indices[cursor + i];
            int direction = -1, chain = -1;
            if (index < 0)
            {
                return false;
            }
            if (index < ns)
            {
                direction = euclideanDirection(state, index, 0, 0);
                if (direction == -2)
                {
                    direction = -1;
                    chain = index;
                }
            }
            else if (index < ns + control_size)
            {
                direction = state.tangentSize() + index - ns;
            }
            else if (index >= graph_inputs && dependent[index])
            {
                chain = index;
            }
            directions.push_back(direction);
            chained.push_back(chain);
        }
    }
    else
    {
        int offset = 0;
        if (matchingComponent(state, input_space, indices, cursor, 0, 0,
                              offset))
        {
            for (int i = 0; i < input_space.tangentSize(); ++i)
            {
                directions.push_back(offset + i);
                chained.push_back(-1);
            }
        }
        else
        {
            for (int i = 0; i < size; ++i)
            {
                const int index = indices[cursor + i];
                if (index < 0 || dependent[index])
                {
                    return false;
                }
            }
            directions.insert(directions.end(), input_space.tangentSize(), -1);
            chained.insert(chained.end(), input_space.tangentSize(), -1);
        }
    }
    cursor += size;
    return true;
}

class GraphFunction final : public Function,
                            public StageTangentLinearization,
                            public StageTangentQuadratic,
                            public SymbolicStageSource
{
  public:
    GraphFunction(int nin, std::vector<Operation> operations,
                  casadi::Function symbolic_stage,
                  std::vector<int> output_selection = {})
        : Function(nin, operations.back().function->outputSize()),
          _operations(std::move(operations)),
          _symbolicStage(std::move(symbolic_stage)),
          _outputSelection(std::move(output_selection))
    {
        int size = nin;
        _exact = true;
        for (const auto &op : _operations)
        {
            Workspace w;
            w.function = op.function->clone();
            w.casadi = op.native
                ? nullptr
                : dynamic_cast<CasadiFunction *>(w.function.get());
            w.offset = size;
            w.input.resize(op.function->inputSize());
            for (int index : op.inputs)
            {
                if (index < 0 || index >= size)
                {
                    throw std::invalid_argument("invalid graph dependency");
                }
            }
            if (op.inputs.size() != size_t(op.function->inputSize()))
            {
                throw std::invalid_argument("graph input dimension mismatch");
            }
            size += op.function->outputSize();
            _exact = _exact && op.function->hasHessian();
            _work.push_back(std::move(w));
        }
        _values.resize(size);
    }
    std::unique_ptr<Function> clone() const override
    {
        return std::make_unique<GraphFunction>(inputSize(), _operations,
                                               _symbolicStage,
                                               _outputSelection);
    }
    const casadi::Function &symbolicStage() const override
    {
        return _symbolicStage;
    }
    bool hasHessian() const override
    {
        return _exact;
    }
    void valueAndStageLinearization(Input input, const StateSpace &state_space,
                                    int control_size, MatrixInput retraction,
                                    VectorOutput value,
                                    MatrixOutput jac) override
    {
        if (retraction.rows() != state_space.stateSize() ||
            retraction.cols() != state_space.tangentSize() ||
            !horizon::allFinite(retraction))
        {
            throw std::invalid_argument("graph stage retraction mismatch");
        }
        valueAndStageLinearizationLazy(input, state_space, control_size,
                                       StageGeometry(retraction), value, jac);
    }
    void valueAndStageLinearizationLazy(Input input,
                                        const StateSpace &state_space,
                                        int control_size,
                                        const StageGeometry &geometry,
                                        VectorOutput value,
                                        MatrixOutput jac) override
    {
        prepareStage(state_space, control_size);
        const int ns = state_space.stateSize(), nt = state_space.tangentSize();
        if (control_size < 0 || input.size() != inputSize() ||
            input.size() < ns + control_size || value.size() != outputSize() ||
            jac.rows() != outputSize() || jac.cols() != nt + control_size ||
            !horizon::allFinite(input))
        {
            throw std::invalid_argument("graph stage linearization mismatch");
        }
        forwardStage(input, geometry, nt + control_size, value, jac);
        if (!horizon::allFinite(value) || !horizon::allFinite(jac))
        {
            throw EvaluationError("graph stage linearization is not finite");
        }
    }
    bool hasStageTangentOutput(const StateSpace &state, int controls) override
    {
        prepareStage(state, controls);
        return _tangentOutput;
    }
    void valueAndStageTangentOutputLinearization(Input input,
                                                 const StateSpace &state,
                                                 int controls,
                                                 const StageGeometry &geometry,
                                                 VectorOutput value,
                                                 MatrixOutput jac) override
    {
        prepareStage(state, controls);
        const int ns = state.stateSize(), nt = state.tangentSize();
        if (!_tangentOutput)
        {
            throw std::logic_error("graph has no stage tangent output");
        }
        if (controls < 0 || input.size() != inputSize() ||
            input.size() < ns + controls || value.size() != ns ||
            jac.rows() != nt || jac.cols() != nt + controls ||
            !horizon::allFinite(input))
        {
            throw std::invalid_argument("graph tangent output mismatch");
        }
        forwardStage(input, geometry, nt + controls, value, jac, true);
        if (!horizon::allFinite(value) || !horizon::allFinite(jac))
        {
            throw EvaluationError("graph tangent output is not finite");
        }
    }
    void valueAndStageQuadratic(Input input, const StateSpace &state,
                                int control_size, MatrixInput retraction,
                                VectorOutput value, VectorOutput gradient,
                                MatrixOutput hessian) override
    {
        if (retraction.rows() != state.stateSize() ||
            retraction.cols() != state.tangentSize() || !horizon::allFinite(retraction))
        {
            throw std::invalid_argument("graph quadratic retraction mismatch");
        }
        valueAndStageQuadraticLazy(input, state, control_size,
                                   StageGeometry(retraction), value, gradient,
                                   hessian);
    }
    void valueAndStageQuadraticLazy(Input input, const StateSpace &state,
                                    int control_size,
                                    const StageGeometry &geometry,
                                    VectorOutput value, VectorOutput gradient,
                                    MatrixOutput hessian) override
    {
        if (outputSize() != 1)
        {
            throw std::invalid_argument("graph stage quadratic mismatch");
        }
        stageQuadratic(input, state, control_size, geometry,
                       Vector::Ones(1), value, gradient, hessian);
    }
    bool hasWeightedStageHessian() const override
    {
        return _exact;
    }
    void weightedStageHessianLazy(Input input, const StateSpace &state,
                                  int control_size,
                                  const StageGeometry &geometry, Input weights,
                                  MatrixOutput hessian) override
    {
        _weightedValue.resize(outputSize());
        _weightedGradient.resize(state.tangentSize() + control_size);
        stageQuadratic(input, state, control_size, geometry, weights,
                       _weightedValue, _weightedGradient, hessian);
    }
    /** value, gradient and Hessian of weights' f in stage tangent
     * coordinates; the reverse sweep is seeded with weights. */
    void stageQuadratic(Input input, const StateSpace &state, int control_size,
                        const StageGeometry &geometry, Input weights,
                        VectorOutput value, VectorOutput gradient,
                        MatrixOutput hessian)
    {
        prepareStage(state, control_size);
        const int ns = state.stateSize(), nt = state.tangentSize();
        const int nd = nt + control_size;
        if (!_exact || weights.size() != outputSize() ||
            input.size() != inputSize() ||
            control_size < 0 || input.size() < ns + control_size ||
            value.size() != outputSize() || gradient.size() != nd ||
            hessian.rows() != nd || hessian.cols() != nd || !horizon::allFinite(input))
        {
            throw std::invalid_argument("graph stage quadratic mismatch");
        }
        _values.head(inputSize()) = input;
        _directional.setZero(_values.size(), nd);
        if (_needsQuadraticRetraction)
        {
            _directional.topLeftCorner(ns, nt) = geometry.retraction();
        }
        else
        {
            seedIdentityCoordinates(_directional);
        }
        _directional.block(ns, nt, control_size, control_size).setIdentity();
        for (size_t i = 0; i < _work.size(); ++i)
        {
            auto &w = _work[i];
            const auto &op = _operations[i];
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                w.input(j) = _values(op.inputs[j]);
            }
            auto *local = w.local;
            const auto *local_space =
                local ? local->localInputSpace() : nullptr;
            if (w.localQuadratic)
            {
                w.jac.resize(w.function->outputSize(),
                             local_space->tangentSize());
                local->valueAndTangentLinearization(
                    w.input,
                    _values.segment(w.offset, w.function->outputSize()), w.jac);
                auto result =
                    _directional.middleRows(w.offset, w.function->outputSize());
                result.setZero();
                for (int j = 0; j < local_space->tangentSize(); ++j)
                {
                    if (w.nativeDirections[j] >= 0)
                    {
                        result.col(w.nativeDirections[j]) += w.jac.col(j);
                    }
                }
                if (w.hasChained)
                {
                    addChained(w, w.jac, result);
                    tangentSeeds(w, nd);
                }
            }
            else
            {
                if (op.native && local_space)
                {
                    CompatibilityDiagnostics::hit(
                        op.function.get(), CompatibilityKind::AmbientBridge);
                }
                w.jac.resize(w.function->outputSize(), w.input.size());
                w.inputJac.resize(w.input.size(), nd);
                for (size_t j = 0; j < op.inputs.size(); ++j)
                {
                    w.inputJac.row(j) = _directional.row(op.inputs[j]);
                }
                w.function->valueAndJacobian(
                    w.input,
                    _values.segment(w.offset, w.function->outputSize()), w.jac);
                _directional.middleRows(w.offset, w.function->outputSize())
                    .noalias() = w.jac * w.inputJac;
            }
        }
        value = _values.tail(outputSize());
        _adjoint.setZero(_values.size());
        _adjoint.tail(outputSize()) = weights;
        gradient.setZero();
        hessian.setZero();
        for (int i = int(_work.size()) - 1; i >= 0; --i)
        {
            auto &w = _work[i];
            const auto &indices = _operations[i].inputs;
            const int m = w.function->outputSize();
            const auto weights = _adjoint.segment(w.offset, m);
            if (w.localQuadratic)
            {
                auto *local =
                    dynamic_cast<TangentLinearization *>(w.function.get());
                const int n = int(w.nativeDirections.size());
                w.hess.resize(n, n);
                local->weightedTangentHessian(w.input, weights, w.hess);
                if (w.hasChained)
                {
                    // Chain rule through the chained inputs' directional rows;
                    // their adjoint continues into the producing operations.
                    w.product.noalias() = w.hess * w.tangentSeeds;
                    hessian.noalias() +=
                        w.tangentSeeds.transpose() * w.product;
                    for (int a = 0; a < n; ++a)
                    {
                        const double g = w.jac.col(a).dot(weights);
                        if (w.nativeDirections[a] >= 0)
                        {
                            gradient(w.nativeDirections[a]) += g;
                        }
                        else if (w.chained[a] >= 0)
                        {
                            _adjoint(w.chained[a]) += g;
                        }
                    }
                    continue;
                }
                for (int a = 0; a < n; ++a)
                {
                    const int ia = w.nativeDirections[a];
                    if (ia < 0)
                    {
                        continue;
                    }
                    gradient(ia) += w.jac.col(a).dot(weights);
                    for (int b = 0; b < n; ++b)
                    {
                        const int ib = w.nativeDirections[b];
                        if (ib >= 0)
                        {
                            hessian(ia, ib) += w.hess(a, b);
                        }
                    }
                }
            }
            else
            {
                w.hess.resize(w.input.size(), w.input.size());
                w.function->weightedHessian(w.input, weights, w.hess);
                w.product.noalias() = w.hess * w.inputJac;
                hessian.noalias() += w.inputJac.transpose() * w.product;
                for (size_t j = 0; j < indices.size(); ++j)
                {
                    _adjoint(indices[j]) += w.jac.col(j).dot(weights);
                }
            }
        }
        if (!_needsQuadraticRetraction)
        {
            // Only identity-retraction coordinates are read: additive chart,
            // zero curvature.
            for (int i = 0; i < ns; ++i)
            {
                if (_identityTangent[i] >= 0)
                {
                    gradient(_identityTangent[i]) += _adjoint(i);
                }
            }
        }
        else if (!_adjoint.head(ns).isZero(0))
        {
            gradient.head(nt).noalias() +=
                geometry.retraction().transpose() * _adjoint.head(ns);
        }
        gradient.tail(control_size) += _adjoint.segment(ns, control_size);
        if (_needsQuadraticRetraction && !_adjoint.head(ns).isZero(0))
        {
            _stageCurvature.resize(nt, nt);
            state.retractionHessian(input.head(ns), _adjoint.head(ns),
                                    _stageCurvature);
            hessian.topLeftCorner(nt, nt) += _stageCurvature;
        }
        if (!horizon::allFinite(value) || !horizon::allFinite(gradient) || !horizon::allFinite(hessian))
        {
            throw EvaluationError("graph stage quadratic is not finite");
        }
    }
    void registerDiagnostics(CompatibilityDiagnostics &diagnostics,
                             const void *identity = nullptr) override
    {
        Function::registerDiagnostics(diagnostics, identity);
        for (size_t i = 0; i < _work.size(); ++i)
        {
            diagnostics.registerIdentity(_operations[i].function.get());
            _work[i].function->registerDiagnostics(
                diagnostics, _operations[i].function.get());
        }
    }
    void prepareStage(const StateSpace &state, int controls) override
    {
        if (_planState == &state && _planControls == controls)
        {
            return;
        }
        _needsRetraction = _needsQuadraticRetraction = false;
        state.identityCoordinates(_identityTangent);
        if (int(_identityTangent.size()) != state.stateSize())
        {
            _identityTangent.assign(state.stateSize(), -1);
        }
        // Structural dependence of every graph value on the stage state and
        // controls (parameters and constants have zero directions).
        std::vector<bool> dependent(_values.size(), false);
        for (int j = 0; j < std::min(inputSize(), state.stateSize() + controls);
             ++j)
        {
            dependent[j] = true;
        }
        for (size_t i = 0; i < _work.size(); ++i)
        {
            auto &w = _work[i];
            const auto &op = _operations[i];
            w.local = dynamic_cast<TangentLinearization *>(w.function.get());
            const auto *space = w.local ? w.local->localInputSpace() : nullptr;
            w.nativeDirections.clear();
            w.chained.clear();
            int cursor = 0;
            w.direct = op.native && space &&
                nativeDirections(*space, state, controls, inputSize(),
                                 dependent, op.inputs, cursor,
                                 w.nativeDirections, w.chained) &&
                cursor == int(op.inputs.size()) &&
                w.nativeDirections.size() == size_t(space->tangentSize());
            w.hasChained = false;
            if (w.direct)
            {
                for (int c : w.chained)
                {
                    w.hasChained = w.hasChained || c >= 0;
                }
            }
            w.dispatch = !w.direct ? Workspace::Dispatch::Ambient
                : w.local->hasTangentJacobianProduct()
                ? Workspace::Dispatch::TangentProduct
                : Workspace::Dispatch::TangentJacobian;
            w.localQuadratic = w.direct && w.local->hasTangentHessian();
            // Ambient consumers need storage directions only for the stage
            // inputs they structurally read; identity-retraction coordinates
            // are seeded without evaluating Rx.
            // Tangent dispatch reads stage storage only through chained
            // Euclidean inputs.
            const int m = w.function->outputSize();
            const auto manifold = [&](int input) {
                return input < state.stateSize() && _identityTangent[input] < 0;
            };
            std::vector<bool> read(op.inputs.size(), true);
            const auto *casadi =
                dynamic_cast<const CasadiFunction *>(w.function.get());
            if (casadi)
            {
                read.assign(op.inputs.size(), false);
                for (auto column : casadi->jacobianColumns())
                {
                    read[column] = true;
                }
            }
            bool ambient = false, chained = false;
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                ambient = ambient || (read[j] && manifold(op.inputs[j]));
            }
            for (int c : w.chained)
            {
                chained = chained || (c >= 0 && manifold(c));
            }
            _needsRetraction =
                _needsRetraction || chained || (ambient && !w.direct);
            _needsQuadraticRetraction = _needsQuadraticRetraction || chained ||
                (ambient && !w.localQuadratic);
            if (casadi)
            {
                const auto &rows = casadi->jacobianRows();
                const auto &cols = casadi->jacobianColumns();
                for (size_t k = 0; k < rows.size(); ++k)
                {
                    if (dependent[op.inputs[cols[k]]])
                    {
                        dependent[w.offset + rows[k]] = true;
                    }
                }
            }
            else
            {
                bool any = false;
                for (int input : op.inputs)
                {
                    any = any || dependent[input];
                }
                for (int r = 0; r < m; ++r)
                {
                    dependent[w.offset + r] = any;
                }
            }
        }
        // Direction rows of stage inputs are unit vectors (identity
        // coordinates, controls), retraction rows, or structurally zero.
        const int ns = state.stateSize(), nt = state.tangentSize();
        _rowKind.assign(_values.size(), ZeroRow);
        for (int i = 0; i < std::min(ns, inputSize()); ++i)
        {
            _rowKind[i] = _identityTangent[i] >= 0 ? _identityTangent[i]
                : _needsRetraction                 ? DenseRow
                                                   : ZeroRow;
        }
        for (int j = 0; j < controls && ns + j < inputSize(); ++j)
        {
            _rowKind[ns + j] = nt + j;
        }
        for (int v = inputSize(); v < int(_values.size()); ++v)
        {
            _rowKind[v] = dependent[v] ? DenseRow : ZeroRow;
        }
        prepareTangentOutput(state);
        _planState = &state;
        _planControls = controls;
    }
    void setEvaluationContext(
        const std::shared_ptr<EvaluationContext> &context) override
    {
        _planState = nullptr;
        for (size_t i = 0; i < _work.size(); ++i)
        {
            // The new context can replace and destroy cached native wrappers.
            // Ambient callers do not rebuild a stage plan before evaluation.
            _work[i].local = nullptr;
            _work[i].direct = _work[i].localQuadratic = false;
            _work[i].outputDynamics = nullptr;
            _work[i].dispatch = Workspace::Dispatch::Ambient;
            if (_operations[i].native)
            {
                if (context)
                {
                    _work[i].function = context->share(_operations[i].function);
                }
                else
                {
                    _work[i].function = _operations[i].function->clone();
                }
            }
            _work[i].function->setEvaluationContext(context);
        }
    }

  private:
    struct Workspace
    {
        enum class Dispatch
        {
            Ambient,
            TangentJacobian,
            TangentProduct
        };
        Dispatch dispatch = Dispatch::Ambient;
        std::shared_ptr<Function> function;
        int offset;
        Vector input;
        Matrix jac, hess, inputJac, cross, product;
        std::vector<int> nativeDirections, chained;
        bool localQuadratic = false, direct = false, hasChained = false;
        TangentLinearization *local = nullptr;
        CasadiFunction *casadi = nullptr;
        // Set when the op's value is a manifold block of the stage output.
        TangentOutputLinearization *outputDynamics = nullptr;
        Matrix tangentSeeds, outputJac;
    };
    struct OutputBlock
    {
        int work, tangent, size;
    };
    // The output is a point of the stage space whose non-identity components
    // are selected, unmodified, from direct TangentDynamics calls: those rows
    // are linearized in the output tangent without retraction or projection.
    void prepareTangentOutput(const StateSpace &state)
    {
        _tangentOutput = false;
        _outputBlocks.clear();
        for (auto &w : _work)
        {
            w.outputDynamics = nullptr;
        }
        const auto *outer = _work.back().casadi;
        if (!outer || outputSize() != state.stateSize() ||
            _outputSelection.size() != size_t(outputSize()))
        {
            return;
        }
        std::vector<std::array<int, 3>> components;
        manifoldComponents(state, 0, 0, components);
        std::vector<std::pair<int, TangentOutputLinearization *>> found;
        for (const auto &[storage, tangent, size] : components)
        {
            (void)size;
            const int source = _outputSelection[storage];
            int index = -1;
            for (size_t i = 0; i + 1 < _work.size(); ++i)
            {
                index = _work[i].offset == source ? int(i) : index;
            }
            if (index < 0 || !_operations[index].native || !_work[index].direct)
            {
                return;
            }
            auto *dynamics = dynamic_cast<TangentOutputLinearization *>(
                _work[index].function.get());
            const auto *component = componentAt(state, storage, 0);
            if (!dynamics || !component ||
                dynamics->localOutputSpace() != component)
            {
                return;
            }
            const int end = source + component->stateSize();
            for (int i = 0; i < component->stateSize(); ++i)
            {
                if (_outputSelection[storage + i] != source + i)
                {
                    return;
                }
            }
            // Only the outer selection may read the prediction.
            for (size_t i = 0; i + 1 < _work.size(); ++i)
            {
                for (int input : _operations[i].inputs)
                {
                    if (input >= source && input < end)
                    {
                        return;
                    }
                }
            }
            const auto &rows = outer->jacobianRows();
            const auto &cols = outer->jacobianColumns();
            for (size_t k = 0; k < rows.size(); ++k)
            {
                const int input = _operations.back().inputs[cols[k]];
                if (input >= source && input < end &&
                    _outputSelection[rows[k]] != input)
                {
                    return;
                }
            }
            found.push_back({index, dynamics});
            _outputBlocks.push_back(
                {index, tangent, component->tangentSize()});
        }
        for (const auto &[index, dynamics] : found)
        {
            _work[index].outputDynamics = dynamics;
        }
        _tangentOutput = true;
    }
    // Components containing non-identity coordinates: {storage, tangent,
    // tangent size}. Products recurse; other spaces form one block.
    void manifoldComponents(const StateSpace &space, int storage, int tangent,
                            std::vector<std::array<int, 3>> &out) const
    {
        bool identity = true;
        for (int i = 0; i < space.stateSize(); ++i)
        {
            identity = identity && _identityTangent[storage + i] >= 0;
        }
        if (identity)
        {
            return;
        }
        if (const auto *product = dynamic_cast<const ProductSpace *>(&space))
        {
            for (const auto &component : product->components())
            {
                manifoldComponents(*component, storage, tangent, out);
                storage += component->stateSize();
                tangent += component->tangentSize();
            }
            return;
        }
        out.push_back({storage, tangent, space.tangentSize()});
    }
    static const StateSpace *componentAt(const StateSpace &space, int storage,
                                         int offset)
    {
        if (const auto *product = dynamic_cast<const ProductSpace *>(&space))
        {
            for (const auto &component : product->components())
            {
                if (storage < offset + component->stateSize())
                {
                    return componentAt(*component, storage, offset);
                }
                offset += component->stateSize();
            }
            return nullptr;
        }
        return storage == offset ? &space : nullptr;
    }
    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    static constexpr int DenseRow = -1, ZeroRow = -2;
    // _rows.row(target) += scale * direction row of graph value `source`.
    void addRow(int target, double scale, int source)
    {
        const int kind = _rowKind[source];
        if (kind >= 0)
        {
            _rows(target, kind) += scale;
        }
        else if (kind == DenseRow)
        {
            _rows.row(target) += scale * _rows.row(source);
        }
    }
    // Materializes the direction row of graph value `source` (dst is zero).
    template <typename Row> void seedRow(Row &&dst, int source)
    {
        const int kind = _rowKind[source];
        if (kind >= 0)
        {
            dst(kind) = 1;
        }
        else if (kind == DenseRow)
        {
            dst = _rows.row(source);
        }
    }
    // Stage forward mode: row-major direction rows, implicit unit seeds, and
    // sparse CasADi Jacobian entries applied directly onto parent rows.
    void forwardStage(Input x, const StageGeometry &geometry, int nd,
                      VectorOutput value, MatrixOutput jac,
                      bool tangent_output = false)
    {
        _values.head(inputSize()) = x;
        _rows.resize(_values.size(), nd);
        if (_needsRetraction)
        {
            const auto &R = geometry.retraction();
            for (int i = 0; i < int(R.rows()); ++i)
            {
                if (_rowKind[i] == DenseRow)
                {
                    _rows.row(i).head(R.cols()) = R.row(i);
                    _rows.row(i).tail(nd - R.cols()).setZero();
                }
            }
        }
        for (size_t i = 0; i < _work.size(); ++i)
        {
            auto &w = _work[i];
            const auto &op = _operations[i];
            const int m = w.function->outputSize(), off = w.offset;
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                w.input(j) = _values(op.inputs[j]);
            }
            auto result = _values.segment(off, m);
            _rows.middleRows(off, m).setZero();
            if (w.casadi)
            {
                const auto &nz =
                    w.casadi->valueAndJacobianNonzeros(w.input, result);
                const auto &rows = w.casadi->jacobianRows();
                const auto &cols = w.casadi->jacobianColumns();
                for (size_t k = 0; k < nz.size(); ++k)
                {
                    addRow(off + int(rows[k]), nz[k], op.inputs[cols[k]]);
                }
                continue;
            }
            auto *local = w.local;
            const auto *local_space =
                local ? local->localInputSpace() : nullptr;
            const int nl = local_space ? local_space->tangentSize() : 0;
            if (tangent_output && w.outputDynamics)
            {
                // Consumed only by the output selection: no ambient rows.
                w.outputJac.resize(
                    w.outputDynamics->localOutputSpace()->tangentSize(), nl);
                w.outputDynamics->valueAndTangentOutputLinearization(
                    w.input, result, w.outputJac);
                continue;
            }
            if (w.dispatch == Workspace::Dispatch::TangentJacobian)
            {
                _localJac.resize(m, nl);
                local->valueAndTangentLinearization(w.input, result,
                                                    _localJac);
                for (int j = 0; j < nl; ++j)
                {
                    const int d = w.nativeDirections[j], c = w.chained[j];
                    if (d >= 0)
                    {
                        for (int r = 0; r < m; ++r)
                        {
                            _rows(off + r, d) += _localJac(r, j);
                        }
                    }
                    else if (c >= 0)
                    {
                        for (int r = 0; r < m; ++r)
                        {
                            addRow(off + r, _localJac(r, j), c);
                        }
                    }
                }
                continue;
            }
            _product.resize(m, nd);
            if (w.dispatch == Workspace::Dispatch::TangentProduct)
            {
                w.tangentSeeds.setZero(nl, nd);
                for (int j = 0; j < nl; ++j)
                {
                    if (w.nativeDirections[j] >= 0)
                    {
                        w.tangentSeeds(j, w.nativeDirections[j]) = 1;
                    }
                    else if (w.chained[j] >= 0)
                    {
                        seedRow(w.tangentSeeds.row(j), w.chained[j]);
                    }
                }
                local->valueAndTangentJacobianProduct(w.input, w.tangentSeeds,
                                                      result, _product);
            }
            else
            {
                if (op.native && local_space)
                {
                    CompatibilityDiagnostics::hit(
                        op.function.get(), CompatibilityKind::AmbientBridge);
                }
                w.inputJac.setZero(op.inputs.size(), nd);
                for (size_t j = 0; j < op.inputs.size(); ++j)
                {
                    seedRow(w.inputJac.row(j), op.inputs[j]);
                }
                w.function->valueAndJacobianProduct(w.input, w.inputJac,
                                                    result, _product);
            }
            _rows.middleRows(off, m) = _product;
        }
        value = _values.tail(outputSize());
        if (!tangent_output)
        {
            jac = _rows.bottomRows(outputSize());
            return;
        }
        // Direction rows typically hold a few nonzeros (e.g. dt v + dt^2/2 a):
        // scatter only those into the column-major Jacobian.
        const int base = int(_values.size()) - outputSize();
        jac.setZero();
        for (int i = 0; i < outputSize(); ++i)
        {
            if (_identityTangent[i] >= 0)
            {
                const auto row = _rows.row(base + i);
                const int t = _identityTangent[i];
                for (int k = 0; k < nd; ++k)
                {
                    if (row(k) != 0)
                    {
                        jac(t, k) = row(k);
                    }
                }
            }
        }
        for (const auto &b : _outputBlocks)
        {
            const auto &w = _work[b.work];
            auto block = jac.middleRows(b.tangent, b.size);
            for (int j = 0; j < int(w.nativeDirections.size()); ++j)
            {
                const int d = w.nativeDirections[j], c = w.chained[j];
                const int kind = c >= 0 ? _rowKind[c] : ZeroRow;
                if (d >= 0 || kind >= 0)
                {
                    block.col(d >= 0 ? d : kind) += w.outputJac.col(j);
                }
                else if (kind == DenseRow)
                {
                    const auto row = _rows.row(c);
                    for (int k = 0; k < nd; ++k)
                    {
                        if (row(k) != 0)
                        {
                            block.col(k) += row(k) * w.outputJac.col(j);
                        }
                    }
                }
            }
        }
    }
    // Tangent seeds of a direct native call: unit rows for mapped stage
    // directions, directional rows of chained Euclidean inputs.
    void tangentSeeds(Workspace &w, int directions)
    {
        const int n = int(w.nativeDirections.size());
        w.tangentSeeds.setZero(n, directions);
        for (int j = 0; j < n; ++j)
        {
            if (w.nativeDirections[j] >= 0)
            {
                w.tangentSeeds(j, w.nativeDirections[j]) = 1;
            }
            else if (w.chained[j] >= 0)
            {
                w.tangentSeeds.row(j) = _directional.row(w.chained[j]);
            }
        }
    }
    void addChained(const Workspace &w, const Matrix &jac,
                    Eigen::Ref<Matrix> result)
    {
        for (int j = 0; j < int(w.chained.size()); ++j)
        {
            if (w.chained[j] >= 0)
            {
                result.noalias() +=
                    jac.col(j) * _directional.row(w.chained[j]);
            }
        }
    }
    void seedIdentityCoordinates(Matrix &directions) const
    {
        for (int i = 0; i < int(_identityTangent.size()); ++i)
        {
            if (_identityTangent[i] >= 0)
            {
                directions(i, _identityTangent[i]) = 1;
            }
        }
    }
    void forward(Input x, bool derivatives)
    {
        _values.head(inputSize()) = x;
        if (derivatives)
        {
            _derivative.topRows(inputSize()).setIdentity();
        }
        for (size_t i = 0; i < _work.size(); ++i)
        {
            auto &w = _work[i];
            const auto &op = _operations[i];
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                w.input(j) = _values(op.inputs[j]);
            }
            if (derivatives)
            {
                w.jac.resize(w.function->outputSize(), w.function->inputSize());
                w.function->valueAndJacobian(
                    w.input,
                    _values.segment(w.offset, w.function->outputSize()), w.jac);
                w.inputJac.resize(w.input.size(), inputSize());
                for (size_t j = 0; j < op.inputs.size(); ++j)
                {
                    w.inputJac.row(j) = _derivative.row(op.inputs[j]);
                }
                _derivative.middleRows(w.offset, w.function->outputSize())
                    .noalias() = w.jac * w.inputJac;
            }
            else
            {
                w.function->evaluate(
                    w.input,
                    _values.segment(w.offset, w.function->outputSize()));
            }
        }
    }
    void evaluateImpl(Input x, VectorOutput value) override
    {
        forward(x, false);
        value = _values.tail(outputSize());
    }
    void jacobianImpl(Input x, MatrixOutput jac) override
    {
        if (_identity.rows() != inputSize())
        {
            _identity.setIdentity(inputSize(), inputSize());
        }
        valueAndJacobianProductImpl(x, _identity, _values.tail(outputSize()),
                                    jac);
    }
    void valueAndJacobianImpl(Input x, VectorOutput value,
                              MatrixOutput jac) override
    {
        if (_identity.rows() != inputSize())
        {
            _identity.setIdentity(inputSize(), inputSize());
        }
        valueAndJacobianProductImpl(x, _identity, value, jac);
    }
    void valueAndJacobianProductImpl(Input x, MatrixInput directions,
                                     VectorOutput value,
                                     MatrixOutput product) override
    {
        forwardDirectional(x, directions, value, product);
    }
    // Ambient forward mode for arbitrary storage directions.
    void forwardDirectional(Input x, MatrixInput directions, VectorOutput value,
                            MatrixOutput product)
    {
        _values.head(inputSize()) = x;
        _directional.resize(_values.size(), directions.cols());
        _directional.topRows(inputSize()) = directions;
        for (size_t i = 0; i < _work.size(); ++i)
        {
            auto &w = _work[i];
            const auto &op = _operations[i];
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                w.input(j) = _values(op.inputs[j]);
            }
            w.inputJac.resize(w.input.size(), directions.cols());
            for (size_t j = 0; j < op.inputs.size(); ++j)
            {
                w.inputJac.row(j) = _directional.row(op.inputs[j]);
            }
            w.function->valueAndJacobianProduct(
                w.input, w.inputJac,
                _values.segment(w.offset, w.function->outputSize()),
                _directional.middleRows(w.offset, w.function->outputSize()));
        }
        value = _values.tail(outputSize());
        product = _directional.bottomRows(outputSize());
    }
    void weightedHessianImpl(Input x, Input weights, MatrixOutput hess) override
    {
        _derivative.resize(_values.size(), inputSize());
        _adjoint.resize(_values.size());
        _H.resize(_values.size(), _values.size());
        forward(x, true);
        _adjoint.setZero();
        _adjoint.tail(outputSize()) = weights;
        _H.setZero();
        for (int i = int(_work.size()) - 1; i >= 0; --i)
        {
            auto &w = _work[i];
            const auto &indices = _operations[i].inputs;
            const int off = w.offset, m = w.function->outputSize();
            w.hess.resize(w.input.size(), w.input.size());
            w.function->weightedHessian(w.input, _adjoint.segment(off, m),
                                        w.hess);
            w.cross.noalias() = w.jac.transpose() * _H.block(off, 0, m, off);
            w.product.noalias() = _H.block(off, off, m, m) * w.jac;
            w.hess.noalias() += w.jac.transpose() * w.product;
            for (size_t a = 0; a < indices.size(); ++a)
            {
                const int ia = indices[a];
                _adjoint(ia) += w.jac.col(a).dot(_adjoint.segment(off, m));
                for (int b = 0; b < off; ++b)
                {
                    _H(ia, b) += w.cross(a, b);
                    _H(b, ia) += w.cross(a, b);
                }
                for (size_t b = 0; b < indices.size(); ++b)
                {
                    _H(ia, indices[b]) += w.hess(a, b);
                }
            }
        }
        hess = _H.topLeftCorner(inputSize(), inputSize());
    }
    std::vector<Operation> _operations;
    casadi::Function _symbolicStage;
    std::vector<Workspace> _work;
    Vector _values, _adjoint;
    Matrix _derivative, _H, _directional, _identity, _localJac, _product,
        _stageCurvature;
    RowMatrix _rows;
    std::vector<int> _rowKind;
    std::vector<int> _outputSelection;
    std::vector<OutputBlock> _outputBlocks;
    bool _tangentOutput = false;
    std::vector<int> _identityTangent;
    const StateSpace *_planState = nullptr;
    int _planControls = -1;
    bool _needsRetraction = true, _needsQuadraticRetraction = true;
    Vector _weightedValue, _weightedGradient;
    bool _exact;
};
} // namespace

SymbolicNativeFunction
SymbolicFunctionManager::addNative(const std::string &name,
                                   std::shared_ptr<const Function> function)
{
    add(name, function);
    SymbolicNativeFunction result;
    result._name = name;
    result._function = std::move(function);
    result._calls = _calls;
    return result;
}
casadi::MX SymbolicNativeFunction::operator()(const casadi::MX &argument) const
{
    if (argument.size2() != 1 || argument.size1() != _function->inputSize())
    {
        throw std::invalid_argument("native symbolic call input size mismatch");
    }
    static std::atomic<unsigned long> id{0};
    auto result =
        casadi::MX::sym("native_" + _name + "_" + std::to_string(id++),
                        _function->outputSize());
    _calls->push_back({argument, result, _function});
    return result;
}

void SymbolicFunctionManager::addExpression(
    const std::string &name, const std::vector<casadi::MX> &inputs,
    const casadi::MX &expression, bool exact)
{
    if (inputs.size() < 2 || expression.size2() != 1 || expression.size1() == 0)
    {
        throw std::invalid_argument("stage expressions require state/control "
                                    "inputs and a vector output");
    }
    int nin = 0;
    std::vector<Parameter> parameters;
    std::set<std::string> inputNames;
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        const auto &x = inputs[i];
        if (!x.is_symbolic() || x.size2() != 1 || !x.sparsity().is_dense() ||
            !inputNames.insert(x.name()).second)
        {
            throw std::invalid_argument(
                "stage inputs must be distinct dense vector symbols");
        }
        nin += x.size1();
        if (i >= 2)
        {
            parameters.push_back({x.name(), int(x.size1())});
        }
    }
    // Only include native calls reachable from this expression. Native call
    // symbols have globally unique names, but reachability uses symbol
    // identity.
    std::vector<bool> used(_calls->size(), false);
    std::vector<casadi::MX> needed = casadi::MX::symvar(expression);
    for (int i = int(_calls->size()) - 1; i >= 0; --i)
    {
        const auto &call = _calls->at(i);
        for (const auto &symbol : needed)
        {
            if (casadi::MX::is_equal(symbol, call.result))
            {
                used[i] = true;
                break;
            }
        }
        if (used[i])
        {
            auto symbols = casadi::MX::symvar(call.argument);
            needed.insert(needed.end(), symbols.begin(), symbols.end());
        }
    }
    std::vector<casadi::MX> symbols = inputs;
    std::vector<int> indices;
    for (int i = 0; i < nin; ++i)
    {
        indices.push_back(i);
    }
    int offset = nin;
    bool dynamics = false;
    std::vector<Operation> operations;
    for (size_t i = 0; i < _calls->size(); ++i)
    {
        if (!used[i])
        {
            continue;
        }
        const auto &call = _calls->at(i);
        std::vector<int> nativeIndices;
        if (!selection(call.argument, symbols, indices, nativeIndices))
        {
            // Rows that select graph values feed the native call directly;
            // only the remaining rows become a numerical CasADi argument.
            nativeIndices = selectedRows(call.argument, symbols, indices);
            std::vector<casadi_int> computed;
            for (int r = 0; r < int(nativeIndices.size()); ++r)
            {
                if (nativeIndices[r] < 0)
                {
                    computed.push_back(r);
                }
            }
            if (!computed.empty())
            {
                operations.push_back(symbolicOperation(
                    name + "_arg_" + std::to_string(i),
                    call.argument(casadi::IM(computed), casadi::Slice()),
                    symbols, indices, exact));
            }
            for (auto r : computed)
            {
                nativeIndices[r] = offset++;
            }
        }
        operations.push_back({call.function, std::move(nativeIndices), true});
        for (int j = 0; j < call.function->outputSize(); ++j)
        {
            indices.push_back(offset++);
        }
        symbols.push_back(call.result);
        dynamics = dynamics ||
            std::dynamic_pointer_cast<const TangentOutputLinearization>(
                call.function);
    }
    // Output rows that select graph values (stage tangent-output dynamics).
    std::vector<int> output_selection;
    if (dynamics)
    {
        output_selection = selectedRows(expression, symbols, indices);
    }
    operations.push_back(symbolicOperation(name + "_outer", expression, symbols,
                                           indices, exact));
    casadi::Function symbolic_stage;
    if (operations.size() == 1)
    {
        std::vector<std::string> input_names;
        for (const auto &input : inputs)
        {
            input_names.push_back(input.name());
        }
        symbolic_stage = casadi::Function(name + "_stage", inputs, {expression},
                                          input_names, {"f"});
    }
    auto function = std::make_shared<GraphFunction>(
        nin, std::move(operations), std::move(symbolic_stage),
        std::move(output_selection));
    if (exact && !function->hasHessian())
    {
        throw std::invalid_argument(
            "exact symbolic costs require Hessians for all native calls");
    }
    add(name, std::move(function), std::move(parameters));
}
} // namespace horizon::ilqr
