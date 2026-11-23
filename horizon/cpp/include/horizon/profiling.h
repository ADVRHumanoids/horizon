#ifndef PROFILING_H
#define PROFILING_H

#include <chrono>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace horizon
{
namespace utils
{

struct Timer
{
    typedef std::chrono::high_resolution_clock hrc;

    typedef std::function<void(const char *, double)> TocCallback;

    Timer(const char *name, TocCallback &cb);

    Timer(std::string name, TocCallback &cb);

    void toc();

    ~Timer();

  private:
    std::string _name_str;
    const char *_name;
    hrc::time_point _t0;
    bool _done;
    TocCallback &_on_toc;
};

/** Timer name built on first use; hot paths then pass a stable C string
 * instead of concatenating a std::string on every call. */
struct TimerName
{
    const char *get(std::string_view prefix, std::string_view name,
                    std::string_view suffix = {})
    {
        if (_value.empty())
        {
            _value.reserve(prefix.size() + name.size() + suffix.size());
            _value.append(prefix).append(name).append(suffix);
        }
        return _value.c_str();
    }

  private:
    std::string _value;
};

struct ProfilingInfo
{
    // Transparent comparator: lookups by C string build no std::string.
    std::map<std::string, std::vector<double>, std::less<>> timings;

    void record(const char *name, double usec)
    {
        auto it = timings.find(std::string_view(name));
        if (it == timings.end())
        {
            it = timings.emplace(name, std::vector<double>()).first;
        }
        it->second.push_back(usec);
    }
};

} // namespace utils
} // namespace horizon

#ifdef HORIZON_PROFILING
#define TIC(name) ::horizon::utils::Timer t_##name(#name, on_timer_toc);
#define TOC(name) t_##name.toc();
#else
#define TIC(name)
#define TOC(name)
#endif

#endif // PROFILING_H
