#include <m1infer/core/gemma4_tokenizer.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <queue>
#include <stdexcept>
#include <utility>

namespace m1infer::core {

namespace {

// U+2581 "▁" LEFT_BLOCK, the SentencePiece metaspace replacement for ' '.
constexpr std::string_view kMetaspace = "\xE2\x96\x81";

// Decodes one UTF-8 codepoint starting at `s[pos]`, advancing `pos`.
// On invalid UTF-8, consumes 1 byte and returns the raw byte as the codepoint.
std::uint32_t next_utf8(std::string_view s, std::size_t& pos) {
    const auto b0 = static_cast<std::uint8_t>(s[pos]);
    if (b0 < 0x80) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0) == 0x80) {
            pos += 2;
            return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
        }
    } else if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
            pos += 3;
            return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        }
    } else if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const auto b1 = static_cast<std::uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<std::uint8_t>(s[pos + 2]);
        const auto b3 = static_cast<std::uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
            pos += 4;
            return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                   ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        }
    }
    ++pos;
    return b0;
}

// If `tok` is a byte-fallback token of the form "<0xNN>", returns NN.
bool parse_byte_token(std::string_view tok, std::uint8_t& out) {
    if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return false;
    }
    auto hexval = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    const int hi = hexval(tok[3]);
    const int lo = hexval(tok[4]);
    if (hi < 0 || lo < 0) return false;
    out = static_cast<std::uint8_t>((hi << 4) | lo);
    return true;
}

std::string metaspace_normalize(std::string_view segment) {
    std::string out;
    out.reserve(segment.size() + 8);
    for (char c : segment) {
        if (c == ' ') {
            out.append(kMetaspace);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

} // namespace

Gemma4Tokenizer::Gemma4Tokenizer(std::vector<std::string> tokens,
                                 std::vector<std::int32_t> token_types,
                                 std::vector<std::string> merges,
                                 std::int32_t bos_token_id,
                                 std::int32_t eos_token_id,
                                 std::int32_t pad_token_id,
                                 std::int32_t unk_token_id,
                                 bool add_bos_token)
    : tokens_(std::move(tokens)),
      token_types_(std::move(token_types)),
      bos_token_id_(bos_token_id),
      eos_token_id_(eos_token_id),
      pad_token_id_(pad_token_id),
      unk_token_id_(unk_token_id),
      add_bos_token_(add_bos_token) {
    if (!token_types_.empty() && token_types_.size() != tokens_.size()) {
        throw std::invalid_argument("token_types size must match tokens size");
    }
    if (token_types_.empty()) {
        token_types_.assign(tokens_.size(), static_cast<std::int32_t>(Gemma4TokenType::Normal));
    }
    vocab_map_.reserve(tokens_.size());
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        const auto id = static_cast<std::int32_t>(i);
        vocab_map_.emplace(tokens_[i], id);
        const std::int32_t tt = token_types_[i];
        if (tt == static_cast<std::int32_t>(Gemma4TokenType::Control) ||
            tt == static_cast<std::int32_t>(Gemma4TokenType::UserDefined)) {
            if (!tokens_[i].empty()) {
                special_tokens_.push_back(SpecialEntry{tokens_[i], id});
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialEntry& a, const SpecialEntry& b) {
                  return a.text.size() > b.text.size();
              });
    for (std::size_t i = 0; i < special_tokens_.size(); ++i) {
        const auto fb = static_cast<unsigned char>(special_tokens_[i].text[0]);
        special_by_first_byte_[fb].push_back(i);
    }
    merge_ranks_.reserve(merges.size());
    for (std::uint32_t rank = 0; rank < merges.size(); ++rank) {
        merge_ranks_.emplace(std::move(merges[rank]), rank);
    }
}

Gemma4Tokenizer Gemma4Tokenizer::from_weight_pack(const weights::WeightPack& pack) {
    const std::string model = pack.get_string_or("tokenizer.ggml.model", "");
    if (model != "gemma4") {
        throw weights::GgufError("expected tokenizer.ggml.model == 'gemma4', got: " + model);
    }
    const auto& tokens = pack.get_string_array("tokenizer.ggml.tokens");
    std::vector<std::int32_t> token_types;
    if (pack.has_kv("tokenizer.ggml.token_type")) {
        token_types = pack.get_i32_array("tokenizer.ggml.token_type");
    }
    const auto& merges = pack.get_string_array("tokenizer.ggml.merges");
    auto opt_id = [&](const char* key) -> std::int32_t {
        return pack.has_kv(key) ? static_cast<std::int32_t>(pack.get_u32(key)) : -1;
    };
    const bool add_bos = pack.get_bool_or("tokenizer.ggml.add_bos_token", false);
    return Gemma4Tokenizer(tokens, std::move(token_types), merges,
                           opt_id("tokenizer.ggml.bos_token_id"),
                           opt_id("tokenizer.ggml.eos_token_id"),
                           opt_id("tokenizer.ggml.padding_token_id"),
                           opt_id("tokenizer.ggml.unknown_token_id"),
                           add_bos);
}

Gemma4Tokenizer Gemma4Tokenizer::from_gguf(const weights::GgufFile& gguf) {
    const std::string model = gguf.get_string_or("tokenizer.ggml.model", "");
    if (model != "gemma4") {
        throw weights::GgufError("expected tokenizer.ggml.model == 'gemma4', got: " + model);
    }
    const auto& tokens = gguf.get_string_array("tokenizer.ggml.tokens");
    std::vector<std::int32_t> token_types;
    if (gguf.has_kv("tokenizer.ggml.token_type")) {
        token_types = gguf.get_i32_array("tokenizer.ggml.token_type");
    }
    const auto& merges = gguf.get_string_array("tokenizer.ggml.merges");
    auto opt_id = [&](const char* key) -> std::int32_t {
        return gguf.has_kv(key) ? static_cast<std::int32_t>(gguf.get_u32(key)) : -1;
    };
    const bool add_bos = gguf.get_bool_or("tokenizer.ggml.add_bos_token", false);
    return Gemma4Tokenizer(tokens, std::move(token_types), merges,
                           opt_id("tokenizer.ggml.bos_token_id"),
                           opt_id("tokenizer.ggml.eos_token_id"),
                           opt_id("tokenizer.ggml.padding_token_id"),
                           opt_id("tokenizer.ggml.unknown_token_id"),
                           add_bos);
}

std::vector<std::int32_t> Gemma4Tokenizer::encode(std::string_view text,
                                                  bool parse_special) const {
    std::vector<std::int32_t> out;
    if (add_bos_token_ && bos_token_id_ >= 0) {
        out.push_back(bos_token_id_);
    }
    if (text.empty()) {
        return out;
    }
    if (!parse_special || special_tokens_.empty()) {
        encode_normal_segment(text, out);
        return out;
    }
    std::size_t pos = 0;
    std::size_t normal_start = 0;
    while (pos < text.size()) {
        const auto& candidates =
            special_by_first_byte_[static_cast<unsigned char>(text[pos])];
        if (candidates.empty()) {
            ++pos;
            continue;
        }
        const SpecialEntry* matched = nullptr;
        const std::string_view rem = text.substr(pos);
        for (const std::size_t idx : candidates) {
            const auto& sp = special_tokens_[idx];
            if (rem.starts_with(sp.text)) {
                matched = &sp;
                break;
            }
        }
        if (matched != nullptr) {
            if (pos > normal_start) {
                encode_normal_segment(text.substr(normal_start, pos - normal_start), out);
            }
            out.push_back(matched->id);
            pos += matched->text.size();
            normal_start = pos;
        } else {
            ++pos;
        }
    }
    if (pos > normal_start) {
        encode_normal_segment(text.substr(normal_start, pos - normal_start), out);
    }
    return out;
}

void Gemma4Tokenizer::encode_normal_segment(std::string_view segment,
                                            std::vector<std::int32_t>& out) const {
    // Pre-tokenizer: maximal runs of '\n' vs non-'\n' (llama.cpp GEMMA4 regex).
    std::size_t pos = 0;
    while (pos < segment.size()) {
        const bool is_newline_run = segment[pos] == '\n';
        std::size_t end = pos + 1;
        while (end < segment.size() && (segment[end] == '\n') == is_newline_run) {
            ++end;
        }
        bpe_encode_piece(metaspace_normalize(segment.substr(pos, end - pos)), out);
        pos = end;
    }
}

void Gemma4Tokenizer::bpe_encode_piece(std::string_view piece,
                                       std::vector<std::int32_t>& out) const {
    if (piece.empty()) return;
    // Fast path: whole piece is a single vocab token (also covers newline runs).
    if (const auto it = vocab_map_.find(std::string(piece)); it != vocab_map_.end()) {
        out.push_back(it->second);
        return;
    }

    struct Symbol {
        std::string text;
        std::size_t byte_begin = 0; // offset into `piece` for byte fallback
        std::size_t byte_len = 0;
        int prev = -1;
        int next = -1;
        std::uint32_t version = 0;
        bool alive = true;
    };

    std::vector<Symbol> syms;
    for (std::size_t p = 0; p < piece.size();) {
        const std::size_t begin = p;
        next_utf8(piece, p);
        Symbol s;
        s.text = std::string(piece.substr(begin, p - begin));
        s.byte_begin = begin;
        s.byte_len = p - begin;
        s.prev = static_cast<int>(syms.size()) - 1;
        syms.push_back(std::move(s));
    }
    for (std::size_t i = 0; i < syms.size(); ++i) {
        syms[i].next = (i + 1 < syms.size()) ? static_cast<int>(i + 1) : -1;
    }

    struct Candidate {
        std::uint32_t rank;
        int left;
        int right;
        std::uint32_t left_ver;
        std::uint32_t right_ver;
        bool operator>(const Candidate& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;
    std::string pair_buf;
    auto push_pair = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        pair_buf.clear();
        pair_buf.append(syms[l].text);
        pair_buf.push_back(' ');
        pair_buf.append(syms[r].text);
        if (const auto it = merge_ranks_.find(pair_buf); it != merge_ranks_.end()) {
            pq.push(Candidate{it->second, l, r, syms[l].version, syms[r].version});
        }
    };
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
        push_pair(static_cast<int>(i), static_cast<int>(i + 1));
    }
    while (!pq.empty()) {
        const Candidate top = pq.top();
        pq.pop();
        Symbol& left = syms[top.left];
        Symbol& right = syms[top.right];
        if (!left.alive || !right.alive || left.version != top.left_ver ||
            right.version != top.right_ver || left.next != top.right) {
            continue;
        }
        left.text.append(right.text);
        left.byte_len += right.byte_len;
        ++left.version;
        right.alive = false;
        left.next = right.next;
        if (right.next >= 0) {
            syms[right.next].prev = top.left;
        }
        push_pair(left.prev, top.left);
        push_pair(top.left, left.next);
    }

    for (int idx = 0; idx >= 0; idx = syms[idx].next) {
        const Symbol& s = syms[idx];
        if (const auto it = vocab_map_.find(s.text); it != vocab_map_.end()) {
            out.push_back(it->second);
            continue;
        }
        // Byte fallback: only single-codepoint symbols can be unmerged.
        bool fell_back = false;
        if (s.byte_len > 0) {
            fell_back = true;
            for (std::size_t k = 0; k < s.byte_len; ++k) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>",
                              static_cast<unsigned char>(piece[s.byte_begin + k]));
                const auto bit = vocab_map_.find(buf);
                if (bit == vocab_map_.end()) {
                    fell_back = false;
                    break;
                }
                out.push_back(bit->second);
            }
            if (fell_back) continue;
            // Partial fallback appended ids; if a byte token is missing we
            // cannot cleanly retract, so fall through to unk only when no
            // byte token existed at all for this symbol.
        }
        if (unk_token_id_ >= 0) {
            out.push_back(unk_token_id_);
        } else {
            throw std::runtime_error("Gemma4Tokenizer: BPE symbol missing from vocab and no unk token");
        }
        (void)fell_back;
    }
}

std::string Gemma4Tokenizer::decode(std::span<const std::int32_t> token_ids,
                                    bool skip_special_tokens) const {
    std::string out;
    for (std::int32_t id : token_ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size()) {
            throw std::out_of_range("token ID out of vocab range");
        }
        const std::int32_t tt = token_types_[id];
        const bool is_special =
            tt == static_cast<std::int32_t>(Gemma4TokenType::Control) ||
            tt == static_cast<std::int32_t>(Gemma4TokenType::UserDefined);
        if (skip_special_tokens &&
            (is_special || tt == static_cast<std::int32_t>(Gemma4TokenType::Unused))) {
            continue;
        }
        const std::string& tok = tokens_[id];
        if (is_special) {
            out.append(tok);
            continue;
        }
        std::uint8_t byte_val = 0;
        if (parse_byte_token(tok, byte_val) &&
            tt == static_cast<std::int32_t>(Gemma4TokenType::Byte)) {
            out.push_back(static_cast<char>(byte_val));
            continue;
        }
        // Metaspace inverse: "▁" -> ' '.
        std::size_t pos = 0;
        while (pos < tok.size()) {
            if (tok.compare(pos, kMetaspace.size(), kMetaspace) == 0) {
                out.push_back(' ');
                pos += kMetaspace.size();
            } else {
                out.push_back(tok[pos]);
                ++pos;
            }
        }
    }
    return out;
}

std::int32_t Gemma4Tokenizer::token_to_id(std::string_view token) const {
    const auto it = vocab_map_.find(std::string(token));
    return it == vocab_map_.end() ? -1 : it->second;
}

std::string_view Gemma4Tokenizer::id_to_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size()) {
        return {};
    }
    return tokens_[id];
}

} // namespace m1infer::core
