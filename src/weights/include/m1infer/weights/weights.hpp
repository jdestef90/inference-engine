#pragma once

#include <string>
#include <string_view>

namespace m1infer::weights {

// Bootstrap stub (ticket #17 implements the real GGUF loader).
inline std::string_view version() { return "m1infer weights 0.1.0 (stub)"; }

} // namespace m1infer::weights