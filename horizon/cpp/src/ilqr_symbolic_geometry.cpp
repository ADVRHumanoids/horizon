#include "ilqr/casadi_function.h"
#include "ilqr/state_space.h"
#include <mutex>

namespace horizon::ilqr
{
namespace
{
std::mutex &adapterMutex()
{
    static std::mutex mutex;
    return mutex;
}
using Adapters = std::map<std::type_index, StateSpaceSymbolicAdapter>;
Adapters &adapters()
{
    // CasADi lives in adapters associated with space types; the numerical
    // geometry core has no symbolic dependency. Products dispatch recursively.
    static Adapters result = {
        {typeid(EuclideanSpace),
         {[](const StateSpace &space, const casadi::MX &x, const casadi::MX &dx,
             casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;

              out = x + dx;
              return true;
          },
          [](const StateSpace &space, const casadi::MX &from,
             const casadi::MX &to, casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;

              out = to - from;
              return true;
          }}},
        {typeid(QuaternionSpace),
         {[](const StateSpace &space, const casadi::MX &x, const casadi::MX &dx,
             casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;

              const auto s = MX::dot(dx, dx);
              const auto small = s < 1e-16;
              const auto theta = sqrt(MX::if_else(small, 1, s));
              const auto a =
                  MX::if_else(small, .5 - s / 48, sin(theta / 2) / theta);
              const auto b =
                  MX::if_else(small, 1 - s / 8 + s * s / 384, cos(theta / 2));
              const auto v = x(Slice(0, 3));
              const auto cross = MX::vertcat({v(1) * dx(2) - v(2) * dx(1),
                                              v(2) * dx(0) - v(0) * dx(2),
                                              v(0) * dx(1) - v(1) * dx(0)});
              const auto q = MX::vertcat({b * v + a * (x(3) * dx + cross),
                                          b * x(3) - a * MX::dot(v, dx)});
              out = q / sqrt(MX::dot(q, q));
              return true;
          },
          [](const StateSpace &space, const casadi::MX &from,
             const casadi::MX &to, casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;

              const auto a = from(Slice(0, 3)), b = to(Slice(0, 3));
              const auto cross = MX::vertcat({a(1) * b(2) - a(2) * b(1),
                                              a(2) * b(0) - a(0) * b(2),
                                              a(0) * b(1) - a(1) * b(0)});
              auto v = from(3) * b - to(3) * a - cross;
              auto w = from(3) * to(3) + MX::dot(a, b);
              const auto sign = MX::if_else(w < 0, -1, 1);
              v *= sign;
              w *= sign;
              const auto s2 = MX::dot(v, v);
              const auto small = s2 < 1e-16;
              const auto s = sqrt(MX::if_else(small, 1, s2));
              const auto scale = MX::if_else(small, 2, 2 * atan2(s, w) / s);
              out = scale * v;
              return true;
          }}},
        {typeid(ProductSpace),
         {[](const StateSpace &space, const casadi::MX &x, const casadi::MX &dx,
             casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;
              const auto *product = static_cast<const ProductSpace *>(&space);

              std::vector<MX> parts;
              int ns = 0, nt = 0;
              for (const auto &component : product->components())
              {
                  MX part;
                  if (!symbolicRetraction(
                          *component, x(Slice(ns, ns + component->stateSize())),
                          dx(Slice(nt, nt + component->tangentSize())), part))
                  {
                      return false;
                  }
                  parts.push_back(part);
                  ns += component->stateSize();
                  nt += component->tangentSize();
              }
              out = MX::vertcat(parts);
              return true;
          },
          [](const StateSpace &space, const casadi::MX &from,
             const casadi::MX &to, casadi::MX &out)
          {
              using casadi::MX;
              using casadi::Slice;
              const auto *product = static_cast<const ProductSpace *>(&space);

              std::vector<MX> parts;
              int ns = 0;
              for (const auto &component : product->components())
              {
                  MX part;
                  const auto segment = Slice(ns, ns + component->stateSize());
                  if (!symbolicDifference(*component, from(segment),
                                          to(segment), part))
                  {
                      return false;
                  }
                  parts.push_back(part);
                  ns += component->stateSize();
              }
              out = MX::vertcat(parts);
              return true;
          }}},
    };
    return result;
}
StateSpaceSymbolicAdapter adapterFor(const StateSpace &space)
{
    std::lock_guard lock(adapterMutex());
    auto it = adapters().find(typeid(space));
    return it == adapters().end() ? StateSpaceSymbolicAdapter{} : it->second;
}
} // namespace
void registerStateSpaceSymbolicAdapter(std::type_index type,
                                       StateSpaceSymbolicAdapter adapter)
{
    if (!adapter.integrate || !adapter.difference)
    {
        throw std::invalid_argument(
            "symbolic geometry adapter requires integrate and difference");
    }
    std::lock_guard lock(adapterMutex());
    adapters().insert_or_assign(type, std::move(adapter));
}
bool symbolicRetraction(const StateSpace &space, const casadi::MX &x,
                        const casadi::MX &dx, casadi::MX &out)
{
    const auto adapter = adapterFor(space);
    return adapter.integrate && adapter.integrate(space, x, dx, out);
}
bool symbolicDifference(const StateSpace &space, const casadi::MX &from,
                        const casadi::MX &to, casadi::MX &out)
{
    const auto adapter = adapterFor(space);
    return adapter.difference && adapter.difference(space, from, to, out);
}
} // namespace horizon::ilqr
