#include "ilqr/compatibility_diagnostics.h"

namespace horizon::ilqr
{
thread_local CompatibilityDiagnostics *CompatibilityDiagnostics::_active =
    nullptr;
void CompatibilityDiagnostics::registerIdentity(const void *object,
                                                const void *identity)
{
    _entries.try_emplace(object, Entry{identity ? identity : object, {}});
}
void CompatibilityDiagnostics::record(const void *object,
                                      CompatibilityKind kind)
{
    auto it = _entries.find(object);
    if (it != _entries.end())
    {
        ++it->second.counts.at(static_cast<int>(kind));
    }
}
void CompatibilityDiagnostics::hit(const void *object, CompatibilityKind kind)
{
    if (_active)
    {
        _active->record(object, kind);
    }
}
CompatibilityDiagnostics::Scope::Scope(CompatibilityDiagnostics *diagnostics)
    : _previous(_active)
{
    _active = diagnostics;
}
CompatibilityDiagnostics::Scope::~Scope()
{
    _active = _previous;
}
std::vector<CompatibilityCounter> CompatibilityDiagnostics::summary() const
{
    static const char *reasons[] = {
        "numerical retraction: provide StateSpace::retractionJacobian",
        "generic projection: provide StateSpace::tangentProjection",
        "numerical curvature: provide StateSpace::retractionHessian for exact "
        "costs",
        "numerical difference: provide StateSpace::differenceJacobians",
        "ambient bridge: provide a compatible tangent chart or tangent stage "
        "implementation",
        "local CasADi compilation unsupported: provide a symbolic state-space "
        "adapter",
        "generic manifold transport: specialize this space, normalize stored "
        "states, "
        "or avoid a logarithm branch cut",
        "unfused combined dynamics: override valueAndTangentJacobian"};
    std::vector<CompatibilityCounter> result;
    for (const auto &[object, entry] : _entries)
    {
        for (int k = 0; k < static_cast<int>(CompatibilityKind::Count); ++k)
        {
            if (entry.counts[k])
            {
                result.push_back({entry.identity,
                                  static_cast<CompatibilityKind>(k),
                                  entry.counts[k], reasons[k]});
            }
        }
    }
    return result;
}
} // namespace horizon::ilqr
