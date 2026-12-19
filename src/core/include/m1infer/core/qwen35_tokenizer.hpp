#pragma once

#include <m1infer/weights/gguf.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

enum class TokenType : std::int32_t {
    Normal      = 1,
    Unknown     = 2,
    Control     = 3,
    UserDefined = 4,
    Unused      = 5,
    Byte        = 6,
};

// Native C++ qwen35 byte-BPE tokenizer driven from GGUF metadata
// (ARCHITECTURE.md §5). Supports special/control/user-defined tokens,
// qwen35 pre-tokenizer splitting, GPT-2 byte-level BPE merges, and
// lossless encode/decode round-trips.
class Qwen35Tokenizer {
public:
    Qwen35Tokenizer(std::vector<std::string> tokens,
                    std::vector<std::int32_t> token_types,
                    std::vector<std::string> merges,
                    std::int32_t bos_token_id = -1,
                    std::int32_t eos_token_id = -1,
                    std::int32_t pad_token_id = -1,
                    bool add_bos_token = false);

    static Qwen35Tokenizer from_gguf(const weights::GgufFile& gguf);
    static Qwen35Tokenizer from_weight_pack(const weights::WeightPack& pack);

    std::vector<std::int32_t> encode(std::string_view text,
                                     bool parse_special = true) const;

    std::string decode(std::span<const std::int32_t> token_ids,
                       bool skip_special_tokens = false) const;

    std::size_t vocab_size() const { return tokens_.size(); }
    std::int32_t bos_token_id() const { return bos_token_id_; }
    std::int32_t eos_token_id() const { return eos_token_id_; }
    std::int32_t pad_token_id() const { return pad_token_id_; }
    bool add_bos_token() const { return add_bos_token_; }

    // Returns -1 if not found.
    std::int32_t token_to_id(std::string_view token) const;
    std::string_view id_to_token(std::int32_t id) const;

private:
    struct SpecialEntry {
        std::string text;
        std::int32_t id = -1;
    };

    void encode_normal_segment(std::string_view segment,
                               std::vector<std::int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece,
                          std::vector<std::int32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<std::int32_t> token_types_;
    std::unordered_map<std::string, std::int32_t> vocab_map_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;
    std::vector<SpecialEntry> special_tokens_; // Sorted longest-first
    std::array<std::vector<std::size_t>, 256> special_by_first_byte_;

    std::int32_t bos_token_id_ = -1;
    std::int32_t eos_token_id_ = -1;
    std::int32_t pad_token_id_ = -1;
    bool add_bos_token_ = false;
};

} // namespace m1infer::core
