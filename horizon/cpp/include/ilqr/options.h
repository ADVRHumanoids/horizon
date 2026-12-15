#ifndef ILQR_OPTIONS_H
#define ILQR_OPTIONS_H

#include <string>
#include <vector>

namespace horizon::ilqr
{
/** One iLQR option: its key, value type, default (as text) and meaning. */
struct OptionInfo
{
    std::string name, type, default_value, doc;
};

/** Every option IterativeLQR and the Python wrapper read: the one source
 * for validation, Python introspection and documentation. */
const std::vector<OptionInfo> &optionTable();

/** Keys under this prefix pass through to HPIPM by name. */
inline const std::string &hpipmArgumentPrefix()
{
    static const std::string prefix = "ilqr.hpipm.arg.";
    return prefix;
}

/** True if key is a documented option (or an HPIPM pass-through). */
bool isKnownOption(const std::string &key);

/** Throws std::invalid_argument for an unknown key, naming the closest
 * documented option. */
void checkOption(const std::string &key);
} // namespace horizon::ilqr

#endif
