#pragma once

#include <string>
#include <string_view>

namespace m1infer::server {

// Bootstrap stub (ticket #23 implements the real HTTP/SSE server).
inline std::string_view version() { return "m1infer server 0.1.0 (stub)"; }

} // namespace m1infer::server