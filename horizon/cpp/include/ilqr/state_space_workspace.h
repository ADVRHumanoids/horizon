#ifndef HORIZON_ILQR_STATE_SPACE_WORKSPACE_H
#define HORIZON_ILQR_STATE_SPACE_WORKSPACE_H

#include "function.h"
#include <array>
#include <cstdint>
#include <optional>

namespace horizon::ilqr
{
class StateSpace;

/** Mutable numerical geometry belongs to a node, never to a StateSpace.
 * Exact stored inputs (including quaternion signs) and evaluation generations
 * determine validity. Different roles cannot evict one another's base point.
 */
class StateSpaceWorkspace
{
  public:
    enum class Slot
    {
        Current,
        Predicted,
        StoredNext,
        Trial
    };
    void invalidate();
    const Matrix &retraction(const StateSpace &space, Input x,
                             Slot slot = Slot::Current);
    const Matrix &projection(const StateSpace &space, Input x,
                             Slot slot = Slot::Predicted);
    std::uint64_t generation() const
    {
        return _generation;
    }
    std::size_t retractionComputations() const
    {
        return _retractions;
    }
    std::size_t projectionComputations() const
    {
        return _projections;
    }

  private:
    struct Entry
    {
        Vector base;
        Matrix retraction, projection;
        std::uint64_t generation = 0;
        bool has_base = false, has_retraction = false, has_projection = false;
    };
    Entry &prepare(const StateSpace &space, Input x, Slot slot);
    std::map<const StateSpace *, std::array<Entry, 4>> _entries;
    std::uint64_t _generation = 1;
    std::size_t _retractions = 0, _projections = 0;
};

/** Internal derivative dispatch receives dimensions without constructing Rx.
 * The matrix constructor keeps existing matrix-based callers compatible.
 * References are valid for the duration of the evaluation only.
 */
class StageGeometry
{
  public:
    StageGeometry(const StateSpace &space, Input x,
                  StateSpaceWorkspace *workspace = nullptr);
    StageGeometry(MatrixInput retraction) : _provided(retraction)
    {
    }
    template <class Derived>
    StageGeometry(const Eigen::MatrixBase<Derived> &retraction)
        : _owned(retraction), _valid(true)
    {
    }
    int tangentSize() const;
    MatrixInput retraction() const;

  private:
    const StateSpace *_space = nullptr;
    std::optional<Input> _x;
    StateSpaceWorkspace *_workspace = nullptr;
    std::optional<MatrixInput> _provided;
    mutable Matrix _owned;
    mutable bool _valid = false;
};
} // namespace horizon::ilqr
#endif
