#include "ilqr/state_space.h"
#include "ilqr/state_space_workspace.h"
#include <cstring>

namespace horizon::ilqr
{
void StateSpaceWorkspace::invalidate()
{
    ++_generation;
    // Explicit clearing also handles generation wraparound.
    for (auto &[space, slots] : _entries)
    {
        for (auto &entry : slots)
        {
            entry.has_base = entry.has_retraction = entry.has_projection =
                false;
        }
    }
}
StateSpaceWorkspace::Entry &
StateSpaceWorkspace::prepare(const StateSpace &space, Input x, Slot slot)
{
    if (x.size() != space.stateSize() || !x.allFinite())
    {
        throw std::invalid_argument("invalid geometry base point");
    }
    auto &entry = _entries[&space].at(static_cast<std::size_t>(slot));
    if (!entry.has_base || entry.generation != _generation ||
        entry.base.size() != x.size() ||
        std::memcmp(entry.base.data(), x.data(), x.size() * sizeof(double)))
    {
        entry.has_base = entry.has_retraction = entry.has_projection = false;
        entry.base = x;
        entry.generation = _generation;
        entry.has_base = true;
    }
    return entry;
}
const Matrix &StateSpaceWorkspace::retraction(const StateSpace &space, Input x,
                                              Slot slot)
{
    auto &entry = prepare(space, x, slot);
    if (!entry.has_retraction)
    {
        entry.retraction.resize(space.stateSize(), space.tangentSize());
        ++_retractions;
        space.retractionJacobian(x, entry.retraction);
        if (!entry.retraction.allFinite())
        {
            throw EvaluationError("nonfinite state retraction");
        }
        entry.has_retraction = true;
    }
    return entry.retraction;
}
const Matrix &StateSpaceWorkspace::projection(const StateSpace &space, Input x,
                                              Slot slot)
{
    auto &entry = prepare(space, x, slot);
    if (!entry.has_projection)
    {
        entry.projection.resize(space.tangentSize(), space.stateSize());
        ++_projections;
        space.tangentProjection(x, entry.projection);
        if (!entry.projection.allFinite())
        {
            throw EvaluationError("nonfinite tangent projection");
        }
        entry.has_projection = true;
    }
    return entry.projection;
}
StageGeometry::StageGeometry(const StateSpace &space, Input x,
                             StateSpaceWorkspace *workspace)
    : _space(&space), _x(x), _workspace(workspace)
{
}
int StageGeometry::tangentSize() const
{
    return _provided ? _provided->cols()
        : _space     ? _space->tangentSize()
                     : _owned.cols();
}
MatrixInput StageGeometry::retraction() const
{
    if (_provided)
    {
        return *_provided;
    }
    if (!_space)
    {
        return _owned;
    }
    if (_workspace)
    {
        return _workspace->retraction(*_space, *_x);
    }
    if (!_valid)
    {
        _owned.resize(_space->stateSize(), _space->tangentSize());
        _space->retractionJacobian(*_x, _owned);
        if (!_owned.allFinite())
        {
            throw EvaluationError("nonfinite state retraction");
        }
        _valid = true;
    }
    return _owned;
}
} // namespace horizon::ilqr
