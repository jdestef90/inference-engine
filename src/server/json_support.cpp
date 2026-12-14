// Thin translation unit for nlohmann/json (ADR-0005).
//
// nlohmann/json is a header-only library, but including it directly in
// server.cpp would slow rebuilds of the core server code. This TU isolates
// the header parsing cost so changes to server.cpp don't re-parse the JSON
// headers.
//
// Ticket #23 will add the actual JSON serialization/deserialization helpers
// here (e.g., request/response models, streaming chunk parsers).

#include <nlohmann/json.hpp>

// Placeholder: ticket #23 implements the real JSON support.
namespace m1infer::server::json {

// Intentionally empty — this TU exists to isolate nlohmann/json compile cost.

} // namespace m1infer::server::json