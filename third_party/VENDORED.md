# Vendored dependencies

Exactly four zero-dependency libraries are vendored here (ADR-0005). Builds are
100% offline: nothing is fetched at configure or build time. All headers are
exposed to first-party targets as `SYSTEM` includes so strict warnings never
apply to vendored code.

| Library | Version / commit | License | Used by | Notes |
|---|---|---|---|---|
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | `v0.70.0` | MIT | `server` | HTTP/1.1 + SSE; single header `httplib.h` |
| [nlohmann/json](https://github.com/nlohmann/json) | `v3.12.0` | MIT | `server`, `core` | Single header `nlohmann/json.hpp`; wrapped behind thin translation units |
| [google/minja](https://github.com/google/minja) | `021c2293c187789ef13d56c6cfd89c9b134fd80f` (main) | MIT | `server` | Jinja2 chat-template subset; header-only, depends on nlohmann/json; wrapped behind a thin translation unit. Local patch: adds Jinja's `sort` filter (`attribute=` is used by the Qwen4 chat template) |
| [doctest](https://github.com/doctest/doctest) | `v2.5.3` | MIT/UTC (dual) | tests only | Never linked into `m1infer` |

## SHA-256 fingerprints

```
cfd518a3ef90f67e1f3ba514df23fb3627437de1a2feeba78cf5062a40021421  doctest/include/doctest/doctest.h
87db93c98fd215b70b6f8908f55015a696cd92564dd4fced19bb11f103d475d4  minja/include/minja/chat-template.hpp
a26c36c34b179ea599fe312db95e503f1d929b0e62835fcc706a1ed5300720f7  minja/include/minja/minja.hpp
aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63  nlohmann-json/include/nlohmann/json.hpp
```

## Updating

Re-download the pinned file(s) from the upstream tag/commit, refresh the
fingerprints above, and keep each library's license file next to its headers.