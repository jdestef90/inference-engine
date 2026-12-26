#include "ane_offline_compile.hpp"

#include <m1infer/core/ane_bundle.hpp>

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <stdexcept>
#include <system_error>

namespace m1infer::cli {

namespace {

std::string ns_error_message(NSError* err, const char* fallback) {
    if (err == nil) {
        return fallback;
    }
    NSString* desc = err.localizedDescription;
    return desc != nil ? std::string(desc.UTF8String) : std::string(fallback);
}

} // namespace

std::uint64_t ane_compile_mlpackage_offline(const std::filesystem::path& mlpackage_dir,
                                            const std::filesystem::path& dst_mlmodelc_dir) {
    @autoreleasepool {
        NSString* ns_pkg = [NSString stringWithUTF8String:mlpackage_dir.c_str()];
        NSURL* pkg_url = [NSURL fileURLWithPath:ns_pkg];
        if (pkg_url == nil) {
            throw std::invalid_argument("ane pack: invalid .mlpackage path: " +
                                        mlpackage_dir.string());
        }

        NSError* err = nil;
        NSURL* compiled_url = [MLModel compileModelAtURL:pkg_url error:&err];
        if (compiled_url == nil) {
            throw std::runtime_error("ane pack: CoreML compileModelAtURL failed: " +
                                     ns_error_message(err, "unknown CoreML error"));
        }

        const std::filesystem::path tmp_compiled(compiled_url.path.UTF8String);
        std::filesystem::create_directories(dst_mlmodelc_dir.parent_path());

        std::error_code ec;
        std::filesystem::remove_all(dst_mlmodelc_dir, ec);

        // Prefer atomic rename when on the same filesystem; fall back to
        // recursive copy + delete when CoreML compiles into a different volume.
        ec.clear();
        std::filesystem::rename(tmp_compiled, dst_mlmodelc_dir, ec);
        if (ec) {
            ec.clear();
            std::filesystem::copy(tmp_compiled, dst_mlmodelc_dir,
                                  std::filesystem::copy_options::recursive |
                                      std::filesystem::copy_options::copy_symlinks,
                                  ec);
            std::error_code rm_ec;
            std::filesystem::remove_all(tmp_compiled, rm_ec);
            if (ec) {
                throw std::runtime_error("ane pack: failed to move compiled .mlmodelc to " +
                                         dst_mlmodelc_dir.string() + ": " + ec.message());
            }
        }

        return core::directory_size_bytes(dst_mlmodelc_dir);
    }
}

void ane_warmup_mlmodelc_offline(const std::filesystem::path& mlmodelc_dir) {
    @autoreleasepool {
        NSString* ns_path = [NSString stringWithUTF8String:mlmodelc_dir.c_str()];
        NSURL* model_url = [NSURL fileURLWithPath:ns_path];
        if (model_url == nil) {
            throw std::invalid_argument("ane pack: invalid .mlmodelc path: " +
                                        mlmodelc_dir.string());
        }

        MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError* err = nil;
        MLModel* model = [MLModel modelWithContentsOfURL:model_url
                                           configuration:cfg
                                                   error:&err];
        if (model == nil) {
            throw std::runtime_error(
                "ane pack: CoreML warmup modelWithContentsOfURL failed for " +
                mlmodelc_dir.string() + ": " +
                ns_error_message(err, "unknown CoreML error"));
        }
        (void)model;
    }
}

} // namespace m1infer::cli
