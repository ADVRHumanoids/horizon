#ifndef HORIZON_FINITE_H
#define HORIZON_FINITE_H

#include <Eigen/Core>
#include <cmath>

namespace horizon
{
/** Vectorized replacement for Eigen's allFinite(), whose scalar early-exit
 * loop is significant on hot paths: x * 0 is 0 for finite entries and NaN for
 * NaN or infinite ones, and the sum propagates NaN. Requires IEEE semantics
 * (no -ffinite-math-only / -ffast-math). */
template <typename Derived> bool allFinite(const Eigen::DenseBase<Derived> &x)
{
    return !std::isnan((x.derived().array() * 0.0).sum());
}
} // namespace horizon

#endif
