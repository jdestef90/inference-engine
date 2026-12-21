---
status: accepted
---

# Memory-pressure listener as a core port with a platform adapter

The **Memory Ledger**'s pressure valve (ADR-0006) needs a live
`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` source. It lived in the `metal` library
only because ADR-0005 confines Objective-C++ to that bridge; nothing about it
is Metal. `core` therefore included a Metal header for an OS facility, an
`int` level crossed the seam and was remapped to `MemoryPressureLevel` in the
coordinator, and the server re-exposed pass-through methods for both.

We will keep the port where its consumer is: `core` defines
`MemoryPressureLevel` and a `MemoryPressureListener` interface
(`start(sink)` / `stop()`), the `ModelCoordinator` owns the escalation ladder
and accepts an injected listener, and a new `platform` static library owns the
Darwin dispatch-source adapter in `memory_pressure.mm` plus the single
`memory_pressure_level(unsigned long)` mapping from the dispatch bitmask to
the enum. The server composes the Darwin adapter at `run()`; tests inject a
fake and drive levels directly.

This amends ADR-0005's confinement rule: Objective-C++ stays out of `core`,
`weights` and `server`, but it may live in any platform-bridge library
(`metal` for Metal, `platform` for OS facilities). It does not change the
Memory Ledger contract of ADR-0006.

## Considered Options

- **Core-owned Objective-C++ exception**: put `memory_pressure.mm` in `core`
  with `-fobjc-arc` on that one file. Fewer targets, but it makes `core`
  itself the grab bag ADR-0005 warned about and leaves no seam for a test fake.
- **Leave it in `metal`**: no churn, but the layering keeps lying: `core`
  depends on a GPU bridge for a dispatch source, and the `int` level keeps
  crossing the seam.

## Consequences

- `core` no longer includes a `metal` header for memory pressure.
- One mapping from the dispatch bitmask to `MemoryPressureLevel`.
- The ladder is testable by emitting levels through the port, without
  generating real OS pressure.
- `HttpServer::handle_memory_pressure` (a pure pass-through) is removed; the
  production wiring of the Darwin adapter stays in
  `HttpServer::install_memory_pressure_listener`.
