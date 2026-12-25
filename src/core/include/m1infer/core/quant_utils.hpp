#pragma once

#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/weights/gguf.hpp>

#include <stdexcept>
#include <string>
#include <string_view>

namespace m1infer::core {

// Maps a GGUF/WeightPack tensor type to the Metal kernel QuantType across all
// 7 v1 quant formats (Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ4_NL, IQ3_S) plus
// F16 and F32. Throws std::runtime_error for unsupported types.
inline metal::QuantType to_metal_quant(weights::GgmlType t,
                                       std::string_view context = {}) {
    switch (t) {
        case weights::GgmlType::F32: return metal::QuantType::F32;
        case weights::GgmlType::F16: return metal::QuantType::F16;
        case weights::GgmlType::Q5_0: return metal::QuantType::Q5_0;
        case weights::GgmlType::Q8_0: return metal::QuantType::Q8_0;
        case weights::GgmlType::Q6_K: return metal::QuantType::Q6_K;
        case weights::GgmlType::Q5_K: return metal::QuantType::Q5_K;
        case weights::GgmlType::Q4_K: return metal::QuantType::Q4_K;
        case weights::GgmlType::IQ4_XS: return metal::QuantType::IQ4_XS;
        case weights::GgmlType::IQ4_NL: return metal::QuantType::IQ4_NL;
        case weights::GgmlType::IQ3_S: return metal::QuantType::IQ3_S;
        default: {
            std::string msg;
            if (!context.empty()) {
                msg.append(context);
                msg.append(": ");
            }
            msg.append("unsupported tensor quant type: ");
            msg.append(weights::to_string(t));
            throw std::runtime_error(std::move(msg));
        }
    }
}

} // namespace m1infer::core
