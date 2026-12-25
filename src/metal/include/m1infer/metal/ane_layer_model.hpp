#pragma once

#include <m1infer/metal/ane_shared_surface.hpp>

#include <memory>
#include <string>
#include <vector>

namespace m1infer::metal {

struct AneNamedSurface {
    std::string name;
    const AneSharedSurface* surface = nullptr;
};

// Loads a pre-compiled CoreML .mlmodelc function for ANE execution and runs
// predictions directly over caller-owned AneSharedSurface buffers (zero-copy
// MLMultiArray inputs and MLPredictionOptions.outputBackings). Never triggers
// offline compilation.
class AneLayerModel {
public:
    // Loads pre-compiled `model_path` (.mlmodelc). If `function_name` is
    // non-empty, selects that function from a multi-function MLProgram via
    // MLModelConfiguration.functionName. Throws on non-.mlmodelc paths.
    explicit AneLayerModel(const std::string& model_path,
                           const std::string& function_name = "");
    ~AneLayerModel();

    AneLayerModel(const AneLayerModel&) = delete;
    AneLayerModel& operator=(const AneLayerModel&) = delete;
    AneLayerModel(AneLayerModel&& other) noexcept;
    AneLayerModel& operator=(AneLayerModel&& other) noexcept;

    // Executes one synchronous prediction using zero-copy AneSharedSurface
    // bindings for both inputs and outputs. Throws std::runtime_error on CoreML
    // errors or invalid surface bindings.
    void predict(const std::vector<AneNamedSurface>& inputs,
                 const std::vector<AneNamedSurface>& outputs) const;

    const std::string& model_path() const;
    const std::string& function_name() const;
    bool valid() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Returns the CPU-visible contents pointer for a shared-storage id<MTLBuffer>.
void* metal_buffer_contents(void* mtl_buffer);

// Returns macOS version string (NSProcessInfo.operatingSystemVersionString).
// Shared by offline `m1infer pack --ane` and runtime bundle lookup.
std::string ane_host_os_version();

// Returns the default Metal GPU device name (e.g. "Apple M1").
// Shared by offline `m1infer pack --ane` and runtime bundle lookup.
std::string ane_host_gpu_name();

} // namespace m1infer::metal
