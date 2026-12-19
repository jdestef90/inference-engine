// On-demand live verification of the qwen4exp PLE gather against the real
// IQ4_NL n-gram table (not registered with ctest: it needs the model file).
//
// 1. Reads a few real rows from every head region of
//    `per_layer_token_embd.weight` (shard 2) into a compact table.
// 2. Runs the Metal IQ4_NL gather over those rows and compares every value
//    with an independent CPU dequantizer.
// 3. Runs the n-gram hash kernel with the real head offsets/vocabularies/
//    multipliers and checks it against the CPU formula and the real table row
//    count.
//
// Usage: verify_live_qwen4exp_ple [path-to-first-shard.gguf]

#include <m1infer/core/qwen4exp_ple.hpp>
#include <m1infer/core/qwen4exp_runner.hpp>
#include <m1infer/metal/dense_kernels.hpp>
#include <m1infer/metal/ple.hpp>
#include <m1infer/metal/shader_runtime.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/gguf.hpp>
#include M1INFER_EMBEDDED_SHADER_HEADER

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace m1infer;

constexpr std::int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
};

float f16_to_f32(std::uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

// Independent CPU IQ4_NL dequantizer for one row.
std::vector<float> dequant_iq4_nl_row(const std::vector<std::uint8_t>& bytes,
                                     std::uint32_t embd) {
    std::vector<float> out(embd);
    const std::uint32_t blocks = embd / 32;
    for (std::uint32_t b = 0; b < blocks; ++b) {
        const std::uint8_t* block = bytes.data() + static_cast<std::size_t>(b) * 18;
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, block, sizeof(d_bits));
        const float d = f16_to_f32(d_bits);
        for (std::uint32_t i = 0; i < 32; ++i) {
            const std::uint8_t qbyte = block[2 + (i < 16 ? i : i - 16)];
            const std::uint32_t q = (i < 16) ? (qbyte & 0x0Fu) : (qbyte >> 4);
            out[static_cast<std::size_t>(b) * 32 + i] = d * static_cast<float>(kIq4Nl[q]);
        }
    }
    return out;
}

std::uint32_t ref_row(const std::vector<std::uint32_t>& tokens, std::uint32_t t,
                      std::uint32_t h, const core::Qwen4ExpConfig& cfg,
                      std::uint32_t table_rows) {
    const std::uint32_t order = 2u + h / cfg.ple_heads_per_ngram;
    std::uint64_t mixed = 0;
    bool cut = false;
    for (std::uint32_t j = 0; j < order; ++j) {
        std::uint32_t tok = cfg.ple_eos_token_id;
        if (j == 0) {
            tok = tokens[t];
        } else if (!cut) {
            const long pos = static_cast<long>(t) - static_cast<long>(j);
            if (pos < 0) {
                cut = true;
            } else if (tokens[static_cast<std::size_t>(pos)] == cfg.ple_eos_token_id) {
                cut = true;
            } else {
                tok = tokens[static_cast<std::size_t>(pos)];
            }
            if (cut) tok = cfg.ple_eos_token_id;
        }
        mixed ^= static_cast<std::uint64_t>(tok) * cfg.ple_layer_multipliers[j];
    }
    const std::uint64_t row =
        mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h];
    return static_cast<std::uint32_t>(
        std::min(row, static_cast<std::uint64_t>(table_rows - 1)));
}

template <typename T>
metal::ZeroCopyBuffer make_buffer(const T* data, std::size_t count) {
    metal::ZeroCopyBuffer buf(count * sizeof(T));
    std::memcpy(buf.contents(), data, count * sizeof(T));
    return buf;
}

int fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    const std::string path =
        argc > 1 ? argv[1]
                 : "/Users/justin/models/gguf/Qwen4-35B-A3B-UD-IQ4_NL/UD-IQ4_NL/"
                   "Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf";
    try {
        const auto gguf = weights::GgufFile::open(path);
        const auto cfg = core::Qwen4ExpConfig::from_gguf(gguf);
        const auto* table = gguf.find_tensor("per_layer_token_embd.weight");
        if (table == nullptr) {
            return fail("per_layer_token_embd.weight missing");
        }
        const std::uint64_t table_rows = core::ple_table_rows(cfg, gguf);
        const auto pc = core::ple_config(cfg, table_rows);
        std::cout << "table: " << table->dims[0] << " x " << table->dims[1]
                  << " (" << weights::to_string(table->type) << ", shard "
                  << table->shard << "), heads=" << pc.n_heads
                  << ", hc_dim=" << pc.hc_dim() << "\n";
        if (table->type != weights::GgmlType::IQ4_NL) {
            return fail("expected an IQ4_NL PLE table");
        }
        if (cfg.ple_table_rows() >= table_rows) {
            return fail("head vocabulary sum should be smaller than the padded table");
        }

        // ---- Metal setup ----
        metal::MetalDevice device;
        metal::ShaderLibraryOptions opts;
        opts.embedded_shaders = metal::shaders::kEmbeddedShaders;
        opts.embedded_fingerprint = metal::shaders::kShaderFingerprint;
        opts.no_shader_cache = true;
        metal::ShaderRuntime runtime(device.handle(), opts);
        metal::Ple ple(device.handle(), runtime);

        // ---- 1. Real-table slice: gather + IQ4_NL dequant ----
        const std::uint32_t rows_per_head = 4;
        const std::uint32_t n_tokens = rows_per_head;
        const std::uint32_t compact_rows = pc.n_heads * rows_per_head;
        const std::uint32_t embd = pc.embd_per_head;
        const std::size_t row_bytes = (embd / 32) * 18;

        std::vector<std::uint8_t> compact(static_cast<std::size_t>(compact_rows) * row_bytes);
        std::ifstream in(gguf.shard_path(table->shard), std::ios::binary);
        if (!in) {
            return fail("cannot open PLE table shard");
        }
        for (std::uint32_t h = 0; h < pc.n_heads; ++h) {
            for (std::uint32_t r = 0; r < rows_per_head; ++r) {
                const std::uint32_t compact_idx = h * rows_per_head + r;
                const std::uint64_t src =
                    cfg.ple_head_offsets[h] + 1000 + static_cast<std::uint64_t>(r) * 777;
                if (src >= table_rows) {
                    return fail("chosen source row past the table");
                }
                in.seekg(static_cast<std::streamoff>(table->file_offset +
                                                    src * row_bytes));
                in.read(reinterpret_cast<char*>(compact.data() +
                                                static_cast<std::size_t>(compact_idx) *
                                                    row_bytes),
                        static_cast<std::streamsize>(row_bytes));
                if (!in) {
                    return fail("short read from the PLE table");
                }
            }
        }

        std::vector<std::uint32_t> rows(static_cast<std::size_t>(pc.n_heads) * n_tokens);
        for (std::uint32_t h = 0; h < pc.n_heads; ++h) {
            for (std::uint32_t t = 0; t < n_tokens; ++t) {
                rows[h * n_tokens + t] = h * rows_per_head + t;
            }
        }

        auto table_buf = make_buffer(compact.data(), compact.size());
        auto rows_buf = make_buffer(rows.data(), rows.size());
        metal::ZeroCopyBuffer out_buf(static_cast<std::size_t>(pc.n_embd()) * n_tokens *
                                      sizeof(float));
        void* cb = ple.new_command_buffer();
        ple.encode_gather(cb, metal::PleTableType::IQ4_NL, table_buf.native_buffer(), 0,
                          rows_buf.native_buffer(), 0, out_buf.native_buffer(), 0, pc,
                          n_tokens);
        ple.commit_and_wait(cb);

        const float* out = static_cast<const float*>(out_buf.contents());
        std::uint32_t mismatches = 0;
        float max_abs = 0.0f;
        for (std::uint32_t h = 0; h < pc.n_heads; ++h) {
            for (std::uint32_t r = 0; r < rows_per_head; ++r) {
                const std::uint32_t compact_idx = h * rows_per_head + r;
                std::vector<std::uint8_t> bytes(compact.begin() +
                                                   static_cast<long>(compact_idx * row_bytes),
                                               compact.begin() + static_cast<long>(
                                                   (compact_idx + 1) * row_bytes));
                const auto want = dequant_iq4_nl_row(bytes, embd);
                for (std::uint32_t e = 0; e < embd; ++e) {
                    const std::uint32_t d = h * embd + e;
                    const float got = out[static_cast<std::size_t>(d) * n_tokens + r];
                    const float diff = std::fabs(got - want[e]);
                    max_abs = std::max(max_abs, diff);
                    if (diff > 1e-6f) {
                        ++mismatches;
                    }
                }
            }
        }
        std::cout << "gather: " << compact_rows << " real rows, " << pc.n_embd()
                  << " dims, max_abs_diff=" << max_abs
                  << ", mismatches=" << mismatches << "\n";
        if (mismatches != 0) {
            return fail("gather does not match the CPU dequantizer");
        }

        // ---- 2. Hash on the real metadata ----
        const std::vector<std::uint32_t> tokens = {
            9707, 11, 1879, 13, 30, 1000, cfg.ple_eos_token_id, 42, 12345, 7, 9001, 3,
        };
        auto tokens_buf = make_buffer(tokens.data(), tokens.size());
        auto mult_buf = make_buffer(cfg.ple_layer_multipliers.data(),
                                    cfg.ple_layer_multipliers.size());
        auto offsets_buf = make_buffer(cfg.ple_head_offsets.data(),
                                       cfg.ple_head_offsets.size());
        auto vocab_buf = make_buffer(cfg.ple_head_vocab_sizes.data(),
                                     cfg.ple_head_vocab_sizes.size());
        metal::ZeroCopyBuffer hash_rows_buf(static_cast<std::size_t>(pc.n_heads) *
                                            tokens.size() * sizeof(std::uint32_t));
        cb = ple.new_command_buffer();
        ple.encode_rows(cb, tokens_buf.native_buffer(), 0, mult_buf.native_buffer(), 0,
                        offsets_buf.native_buffer(), 0, vocab_buf.native_buffer(), 0,
                        hash_rows_buf.native_buffer(), 0, pc,
                        static_cast<std::uint32_t>(tokens.size()));
        ple.commit_and_wait(cb);

        const auto* got_rows = static_cast<const std::uint32_t*>(hash_rows_buf.contents());
        std::uint32_t hash_mismatches = 0;
        std::uint32_t max_row = 0;
        for (std::uint32_t h = 0; h < pc.n_heads; ++h) {
            for (std::uint32_t t = 0; t < tokens.size(); ++t) {
                const std::uint32_t got = got_rows[h * tokens.size() + t];
                const std::uint32_t want =
                    ref_row(tokens, t, h, cfg, static_cast<std::uint32_t>(table_rows));
                max_row = std::max(max_row, got);
                if (got != want) {
                    ++hash_mismatches;
                }
            }
        }
        std::cout << "hash: " << (pc.n_heads * tokens.size()) << " lookups, max_row="
                  << max_row << " (table rows " << table_rows << "), mismatches="
                  << hash_mismatches << "\n";
        if (hash_mismatches != 0) {
            return fail("hash rows do not match the CPU formula");
        }
        if (max_row >= table_rows) {
            return fail("hash row past the table");
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}
