// Thin translation unit for minja (ADR-0005).
//
// minja is a header-only Jinja2 chat-template subset library. Including it
// directly in server.cpp would slow rebuilds of the core server code. This
// TU isolates the header parsing cost so changes to server.cpp don't re-parse
// the minja headers.
//
// Ticket #23 will add the actual chat-template rendering helpers here (e.g.,
// template loading, variable substitution, streaming token generation).

#include <minja/minja.hpp>

// Placeholder: ticket #23 implements the real chat-template support.
namespace m1infer::server::chat_template {

// Intentionally empty — this TU exists to isolate minja compile cost.

} // namespace m1infer::server::chat_template