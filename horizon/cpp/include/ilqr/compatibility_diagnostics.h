#ifndef HORIZON_ILQR_COMPATIBILITY_DIAGNOSTICS_H
#define HORIZON_ILQR_COMPATIBILITY_DIAGNOSTICS_H
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace horizon::ilqr
{
enum class CompatibilityKind
{
    NumericalRetraction,
    NumericalProjection,
    NumericalCurvature,
    NumericalDifference,
    AmbientBridge,
    LocalCompilation,
    GenericTransport,
    UnfusedDynamics,
    Count
};
struct CompatibilityCounter
{
    const void *identity;
    CompatibilityKind kind;
    std::uint64_t count;
    std::string reason;
};
/** One instance per node. Register before evaluating; recording only searches
 * preallocated entries and increments integers. Reporting belongs to solver.
 */
class CompatibilityDiagnostics
{
  public:
    void registerIdentity(const void *object, const void *identity = nullptr);
    void record(const void *object, CompatibilityKind kind);
    std::vector<CompatibilityCounter> summary() const;
    class Scope
    {
      public:
        explicit Scope(CompatibilityDiagnostics *diagnostics);
        ~Scope();
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;

      private:
        CompatibilityDiagnostics *_previous;
    };
    static void hit(const void *object, CompatibilityKind kind);

  private:
    struct Entry
    {
        const void *identity;
        std::array<std::uint64_t, static_cast<int>(CompatibilityKind::Count)>
            counts{};
    };
    std::map<const void *, Entry> _entries;
    static thread_local CompatibilityDiagnostics *_active;
};
} // namespace horizon::ilqr
#endif
