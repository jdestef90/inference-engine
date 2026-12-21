// Internal helpers shared by the qwen4exp runner, SSM layer and
// full-attention layer. Not installed and not part of the public core API.
#pragma once

#include <m1infer/core/prefill_runner.hpp>
#include <m1infer/core/runner_common.hpp>
#include <m1infer/metal/dense_kernels.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
