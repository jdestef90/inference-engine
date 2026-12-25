#include <m1infer/metal/ane_layer_model.hpp>

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdexcept>
#include <utility>

namespace m1infer::metal {

namespace {

std::string ns_error_message(NSError* err, const char* fallback) {
    if (err == nil) {
        return fallback;
    }
    NSString* desc = err.localizedDescription;
    return desc != nil ? std::string(desc.UTF8String) : std::string(fallback);
}

NSURL* locate_compiled_model(const std::string& path) {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    if (url == nil) {
        throw std::invalid_argument("AneLayerModel: invalid model path: " + path);
    }
    BOOL is_dir = NO;
    if (![[NSFileManager defaultManager] fileExistsAtPath:ns_path isDirectory:&is_dir]) {
        throw std::runtime_error("AneLayerModel: model path does not exist: " + path);
    }
    NSString* ext = ns_path.pathExtension.lowercaseString;
    if (![ext isEqualToString:@"mlmodelc"]) {
        throw std::invalid_argument(
            "AneLayerModel: expected pre-compiled .mlmodelc bundle (use `m1infer pack --ane`): " +
            path);
    }
    return url;
}

} // namespace

struct AneLayerModel::Impl {
    MLModel* model = nil;
    std::string model_path;
    std::string function_name;
};

AneLayerModel::AneLayerModel(const std::string& model_path,
                             const std::string& function_name)
    : impl_(std::make_unique<Impl>()) {
    if (model_path.empty()) {
        throw std::invalid_argument("AneLayerModel: model_path must not be empty");
    }
    @autoreleasepool {
        NSURL* compiled_url = locate_compiled_model(model_path);
        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        if (!function_name.empty()) {
            if (@available(macOS 15.0, *)) {
                cfg.functionName = [NSString stringWithUTF8String:function_name.c_str()];
            } else {
                throw std::runtime_error(
                    "AneLayerModel: functionName requires macOS 15.0+");
            }
        }
        NSError* err = nil;
        impl_->model = [MLModel modelWithContentsOfURL:compiled_url
                                         configuration:cfg
                                                 error:&err];
        if (impl_->model == nil) {
            throw std::runtime_error("AneLayerModel: modelWithContentsOfURL failed: " +
                                     ns_error_message(err, "unknown CoreML load error"));
        }
        impl_->model_path = model_path;
        impl_->function_name = function_name;
    }
}

AneLayerModel::~AneLayerModel() = default;

AneLayerModel::AneLayerModel(AneLayerModel&& other) noexcept = default;
AneLayerModel& AneLayerModel::operator=(AneLayerModel&& other) noexcept = default;

void AneLayerModel::predict(const std::vector<AneNamedSurface>& inputs,
                            const std::vector<AneNamedSurface>& outputs) const {
    if (!valid()) {
        throw std::runtime_error("AneLayerModel::predict: model is not loaded");
    }
    @autoreleasepool {
        NSMutableDictionary<NSString*, id>* in_dict =
            [NSMutableDictionary dictionaryWithCapacity:inputs.size()];
        for (const auto& entry : inputs) {
            if (entry.name.empty() || entry.surface == nullptr || !entry.surface->valid()) {
                throw std::invalid_argument(
                    "AneLayerModel::predict: invalid input surface '" + entry.name + "'");
            }
            NSString* key = [NSString stringWithUTF8String:entry.name.c_str()];
            MLMultiArray* arr = (__bridge MLMultiArray*)entry.surface->multi_array();
            in_dict[key] = arr;
        }

        NSError* err = nil;
        MLDictionaryFeatureProvider* provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:in_dict error:&err];
        if (provider == nil) {
            throw std::runtime_error("AneLayerModel::predict: input provider failed: " +
                                     ns_error_message(err, "unknown error"));
        }

        MLPredictionOptions* opts = [[MLPredictionOptions alloc] init];
        if (!outputs.empty()) {
            NSMutableDictionary<NSString*, id>* backings =
                [NSMutableDictionary dictionaryWithCapacity:outputs.size()];
            for (const auto& entry : outputs) {
                if (entry.name.empty() || entry.surface == nullptr || !entry.surface->valid()) {
                    throw std::invalid_argument(
                        "AneLayerModel::predict: invalid output surface '" + entry.name + "'");
                }
                NSString* key = [NSString stringWithUTF8String:entry.name.c_str()];
                MLMultiArray* arr = (__bridge MLMultiArray*)entry.surface->multi_array();
                backings[key] = arr;
            }
            opts.outputBackings = backings;
        }

        id<MLFeatureProvider> result =
            [impl_->model predictionFromFeatures:provider options:opts error:&err];
        if (result == nil) {
            throw std::runtime_error("AneLayerModel::predict: prediction failed: " +
                                     ns_error_message(err, "unknown CoreML predict error"));
        }
    }
}

const std::string& AneLayerModel::model_path() const {
    static const std::string kEmpty;
    return impl_ ? impl_->model_path : kEmpty;
}

const std::string& AneLayerModel::function_name() const {
    static const std::string kEmpty;
    return impl_ ? impl_->function_name : kEmpty;
}

bool AneLayerModel::valid() const {
    return impl_ && impl_->model != nil;
}

void* metal_buffer_contents(void* mtl_buffer) {
    if (mtl_buffer == nullptr) {
        return nullptr;
    }
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)mtl_buffer;
    return buffer.contents;
}

std::string ane_host_os_version() {
    @autoreleasepool {
        NSString* s = [[NSProcessInfo processInfo] operatingSystemVersionString];
        return s != nil ? std::string(s.UTF8String) : std::string("unknown-macos");
    }
}

std::string ane_host_gpu_name() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil || dev.name == nil) {
            return "unknown-gpu";
        }
        return std::string(dev.name.UTF8String);
    }
}

} // namespace m1infer::metal
