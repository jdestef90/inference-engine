#include <m1infer/core/qwen35_tokenizer.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <utility>

namespace m1infer::core {

namespace {

// Builds the 256-entry GPT-2 byte -> UTF-8 string table and UTF-8 codepoint -> byte map.
struct Gpt2ByteTable {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<std::uint32_t, std::uint8_t> cp_to_byte;

    Gpt2ByteTable() {
        std::uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            std::uint32_t cp = static_cast<std::uint32_t>(b);
            const bool direct = (b >= 33 && b <= 126) ||
                                (b >= 161 && b <= 172) ||
                                (b >= 174 && b <= 255);
            if (!direct) {
                cp = 256 + extra;
                ++extra;
            }
            if (cp < 0x80) {
                byte_to_utf8[b].push_back(static_cast<char>(cp));
            } else {
                byte_to_utf8[b].push_back(static_cast<char>(0xC0 | (cp >> 6)));
                byte_to_utf8[b].push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            cp_to_byte.emplace(cp, static_cast<std::uint8_t>(b));
        }
    }
};

const Gpt2ByteTable& gpt2_table() {
    static const Gpt2ByteTable table;
    return table;
}

// `tokenizer.ggml.pre` selects the pre-tokenizer variant. Only qwen4 differs
// from the original qwen35 rules; every other value (including absent) keeps
// the existing behavior. In particular qwen2 (Qwen3-Next) intentionally maps
// to Qwen35: llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN2 also excludes combining
// marks from a letter run, so no separate variant is needed (ticket #200).
Qwen35Tokenizer::PreTokenizer pre_tokenizer_from_name(std::string_view pre) {
    if (pre == "qwen4") return Qwen35Tokenizer::PreTokenizer::Qwen4;
    return Qwen35Tokenizer::PreTokenizer::Qwen35;
}

// Decodes one UTF-8 codepoint starting at `s[pos]`, advancing `pos`.
// On invalid UTF-8, consumes 1 byte and returns replacement-like raw byte.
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

bool is_unicode_whitespace(std::uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 ||
        cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) {
        return true;
    }
    return cp >= 0x2000 && cp <= 0x200A;
}

bool is_unicode_number(std::uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9) return true;
    if (cp >= 0x00BC && cp <= 0x00BE) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    if (cp >= 0x2150 && cp <= 0x2189) return true;
    return false;
}

// Unicode combining marks (\p{M}) for the qwen4 pre-tokenizer, which keeps
// marks inside a letter run. Only the common combining blocks are covered;
// the qwen35 path never calls this.
bool is_unicode_mark(std::uint32_t cp) {
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x0483 && cp <= 0x0489) ||
        (cp >= 0x0591 && cp <= 0x05BD) || cp == 0x05BF ||
        (cp >= 0x05C1 && cp <= 0x05C2) || (cp >= 0x05C4 && cp <= 0x05C5) ||
        cp == 0x05C7 || (cp >= 0x0610 && cp <= 0x061A) ||
        (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670 ||
        (cp >= 0x06D6 && cp <= 0x06DC) || (cp >= 0x06DF && cp <= 0x06E4) ||
        (cp >= 0x06E7 && cp <= 0x06E8) || (cp >= 0x06EA && cp <= 0x06ED) ||
        cp == 0x0711 || (cp >= 0x0730 && cp <= 0x074A) ||
        (cp >= 0x07A6 && cp <= 0x07B0) || (cp >= 0x07EB && cp <= 0x07F3) ||
        (cp >= 0x0816 && cp <= 0x082D) || (cp >= 0x0859 && cp <= 0x085B) ||
        (cp >= 0x08D3 && cp <= 0x0903) || (cp >= 0x093A && cp <= 0x094F) ||
        (cp >= 0x0951 && cp <= 0x0957) || (cp >= 0x0962 && cp <= 0x0963) ||
        (cp >= 0x0981 && cp <= 0x0983) || (cp >= 0x09BC && cp <= 0x09CD) ||
        (cp >= 0x0A01 && cp <= 0x0A03) || (cp >= 0x0A3C && cp <= 0x0A4D) ||
        (cp >= 0x0B01 && cp <= 0x0B03) || (cp >= 0x0B3C && cp <= 0x0B4D) ||
        (cp >= 0x0C00 && cp <= 0x0C04) || (cp >= 0x0C3E && cp <= 0x0C56) ||
        (cp >= 0x0D00 && cp <= 0x0D03) || (cp >= 0x0D3B && cp <= 0x0D4D) ||
        (cp >= 0x0E31 && cp <= 0x0E4E) || (cp >= 0x0F18 && cp <= 0x0F19) ||
        (cp >= 0x0F71 && cp <= 0x0F84) || (cp >= 0x102B && cp <= 0x103E) ||
        (cp >= 0x135D && cp <= 0x135F) || (cp >= 0x1712 && cp <= 0x1714) ||
        (cp >= 0x17B4 && cp <= 0x17D3) || (cp >= 0x180B && cp <= 0x180D) ||
        (cp >= 0x1920 && cp <= 0x193B) || (cp >= 0x1A17 && cp <= 0x1A1B) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1B00 && cp <= 0x1B04) ||
        (cp >= 0x1B34 && cp <= 0x1B44) || (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x20D0 && cp <= 0x20F0) || (cp >= 0x2CEF && cp <= 0x2CF1) ||
        (cp >= 0x302A && cp <= 0x302F) || (cp >= 0x3099 && cp <= 0x309A) ||
        (cp >= 0xA66F && cp <= 0xA672) || (cp >= 0xA674 && cp <= 0xA67D) ||
        (cp >= 0xA69E && cp <= 0xA69F) || (cp >= 0xA6F0 && cp <= 0xA6F1) ||
        (cp >= 0xA8E0 && cp <= 0xA8F1) || (cp >= 0xFE00 && cp <= 0xFE0F) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) {
        return true;
    }
    return false;
}

bool is_unicode_letter(std::uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp >= 0x00C0 && cp <= 0x00D6) return true;
    if (cp >= 0x00D8 && cp <= 0x00F6) return true;
    if (cp >= 0x00F8 && cp <= 0x02AF) return true;
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek, Cyrillic
    if (cp >= 0x0531 && cp <= 0x0587) return true; // Armenian
    if (cp >= 0x0590 && cp <= 0x08FF) return true; // Hebrew, Arabic, etc.
    if (cp >= 0x0900 && cp <= 0x1FFF) return true; // Indic, Thai, Greek ext, etc.
    if (cp >= 0x2100 && cp <= 0x214F) return false; // Letterlike symbols
    if (cp >= 0x2C00 && cp <= 0x2FEF) return true;
    if (cp >= 0x3040 && cp <= 0x309F) return true; // Hiragana
    if (cp >= 0x30A0 && cp <= 0x30FF) return true; // Katakana
    if (cp >= 0x3100 && cp <= 0x312F) return true; // Bopomofo
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul Syllables
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat Ideographs
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true; // Fullwidth Latin
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    if (cp >= 0xFF66 && cp <= 0xFFDC) return true; // Halfwidth Katakana/Hangul
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true; // CJK Ext B..F
    return false;
}

// Matches qwen35 contraction at `s[pos]`:
// '(?i:s|t|re|ve|m|ll|d)
std::size_t match_contraction(std::string_view s, std::size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') {
        return 0;
    }
    const char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    if (pos + 2 < s.size()) {
        const char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 2])));
        if ((c1 == 'r' && c2 == 'e') ||
            (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

// Advances one qwen35/qwen4 pre-tokenizer piece starting at `pos`.
// `include_marks` selects the qwen4 variant, where \p{M} belongs to a letter
// run ([^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+). The qwen35 variant matches the
// original \p{L}-only behavior exactly.
std::string_view next_qwen35_piece(std::string_view s, std::size_t& pos,
                                   bool include_marks) {
    const std::size_t start = pos;
    auto is_letter = [include_marks](std::uint32_t cp) {
        return is_unicode_letter(cp) || (include_marks && is_unicode_mark(cp));
    };

    // 1. Contractions
    if (const std::size_t clen = match_contraction(s, pos); clen > 0) {
        pos += clen;
        return s.substr(start, clen);
    }

    std::size_t p0 = pos;
    const std::uint32_t cp0 = next_utf8(s, p0);

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (is_letter(cp0)) {
        pos = p0;
        while (pos < s.size()) {
            std::size_t p_next = pos;
            const std::uint32_t cp_next = next_utf8(s, p_next);
            if (!is_letter(cp_next)) break;
            pos = p_next;
        }
        return s.substr(start, pos - start);
    }
    if (cp0 != '\r' && cp0 != '\n' && !is_unicode_number(cp0) && p0 < s.size()) {
        std::size_t p1 = p0;
        const std::uint32_t cp1 = next_utf8(s, p1);
        if (is_letter(cp1)) {
            pos = p1;
            while (pos < s.size()) {
                std::size_t p_next = pos;
                const std::uint32_t cp_next = next_utf8(s, p_next);
                if (!is_letter(cp_next)) break;
                pos = p_next;
            }
            return s.substr(start, pos - start);
        }
    }

    // 3. \p{N} (single digit)
    if (is_unicode_number(cp0)) {
        pos = p0;
        return s.substr(start, pos - start);
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    auto is_punct_or_sym = [include_marks](std::uint32_t c) {
        return !is_unicode_whitespace(c) && !is_unicode_letter(c) && !is_unicode_number(c) &&
               !(include_marks && is_unicode_mark(c));
    };
    std::size_t p_sym = pos;
    bool matched_sym = false;
    if (cp0 == ' ' && p0 < s.size()) {
        std::size_t p1 = p0;
        const std::uint32_t cp1 = next_utf8(s, p1);
        if (is_punct_or_sym(cp1)) {
            p_sym = p1;
            matched_sym = true;
        }
    } else if (is_punct_or_sym(cp0)) {
        p_sym = p0;
        matched_sym = true;
    }
    if (matched_sym) {
        while (p_sym < s.size()) {
            std::size_t p_next = p_sym;
            const std::uint32_t cp_next = next_utf8(s, p_next);
            if (!is_punct_or_sym(cp_next)) break;
            p_sym = p_next;
        }
        while (p_sym < s.size() && (s[p_sym] == '\r' || s[p_sym] == '\n')) {
            ++p_sym;
        }
        pos = p_sym;
        return s.substr(start, pos - start);
    }

    // 5. \s*[\r\n]+
    // 6. \s+(?!\S)
    // 7. \s+
    if (is_unicode_whitespace(cp0)) {
        std::size_t p_ws = p0;
        std::size_t last_ws_prev = pos;
        std::size_t last_newline_end = 0;
        if (cp0 == '\r' || cp0 == '\n') {
            last_newline_end = p0;
        }
        while (p_ws < s.size()) {
            std::size_t p_next = p_ws;
            const std::uint32_t cp_next = next_utf8(s, p_next);
            if (!is_unicode_whitespace(cp_next)) break;
            last_ws_prev = p_ws;
            p_ws = p_next;
            if (cp_next == '\r' || cp_next == '\n') {
                last_newline_end = p_ws;
            }
        }
        if (last_newline_end > 0) {
            pos = last_newline_end;
            return s.substr(start, pos - start);
        }
        if (p_ws < s.size() && last_ws_prev > start) {
            // \s+(?!\S): backtrack by 1 whitespace char so the last space
            // can attach to the following token.
            pos = last_ws_prev;
            return s.substr(start, pos - start);
        }
        pos = p_ws;
        return s.substr(start, pos - start);
    }

    pos = p0;
    return s.substr(start, pos - start);
}

} // namespace

Qwen35Tokenizer::Qwen35Tokenizer(std::vector<std::string> tokens,
                                 std::vector<std::int32_t> token_types,
                                 std::vector<std::string> merges,
                                 std::int32_t bos_token_id,
                                 std::int32_t eos_token_id,
                                 std::int32_t pad_token_id,
                                 bool add_bos_token,
                                 PreTokenizer pre_tokenizer)
    : tokens_(std::move(tokens)),
      token_types_(std::move(token_types)),
      bos_token_id_(bos_token_id),
      eos_token_id_(eos_token_id),
      pad_token_id_(pad_token_id),
      add_bos_token_(add_bos_token),
      pre_tokenizer_(pre_tokenizer) {
    if (!token_types_.empty() && token_types_.size() != tokens_.size()) {
        throw std::invalid_argument("token_types size must match tokens size");
    }
    if (token_types_.empty()) {
        token_types_.assign(tokens_.size(), static_cast<std::int32_t>(TokenType::Normal));
    }

    vocab_map_.reserve(tokens_.size());
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        const auto id = static_cast<std::int32_t>(i);
        vocab_map_.emplace(tokens_[i], id);
        const std::int32_t tt = token_types_[i];
        if (tt == static_cast<std::int32_t>(TokenType::Control) ||
            tt == static_cast<std::int32_t>(TokenType::UserDefined)) {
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
        // Merges are stored as "tokA tokB"; we key directly by "tokA tokB".
        merge_ranks_.emplace(std::move(merges[rank]), rank);
    }
}

Qwen35Tokenizer Qwen35Tokenizer::from_gguf(const weights::GgufFile& gguf) {
    const std::string model = gguf.get_string_or("tokenizer.ggml.model", "");
    if (model != "gpt2") {
        throw weights::GgufError("expected tokenizer.ggml.model == 'gpt2', got: " + model);
    }

    const auto& tokens = gguf.get_string_array("tokenizer.ggml.tokens");
    std::vector<std::int32_t> token_types;
    if (gguf.has_kv("tokenizer.ggml.token_type")) {
        token_types = gguf.get_i32_array("tokenizer.ggml.token_type");
    }
    const auto& merges = gguf.get_string_array("tokenizer.ggml.merges");

    const std::int32_t bos = gguf.has_kv("tokenizer.ggml.bos_token_id")
                                 ? static_cast<std::int32_t>(gguf.get_u32("tokenizer.ggml.bos_token_id"))
                                 : -1;
    const std::int32_t eos = gguf.has_kv("tokenizer.ggml.eos_token_id")
                                 ? static_cast<std::int32_t>(gguf.get_u32("tokenizer.ggml.eos_token_id"))
                                 : -1;
    const std::int32_t pad = gguf.has_kv("tokenizer.ggml.padding_token_id")
                                 ? static_cast<std::int32_t>(gguf.get_u32("tokenizer.ggml.padding_token_id"))
                                 : -1;
    const bool add_bos = gguf.get_bool_or("tokenizer.ggml.add_bos_token", false);
    const std::string pre = gguf.get_string_or("tokenizer.ggml.pre", "");

    return Qwen35Tokenizer(tokens, std::move(token_types), merges, bos, eos, pad, add_bos,
                           pre_tokenizer_from_name(pre));
}

Qwen35Tokenizer Qwen35Tokenizer::from_weight_pack(const weights::WeightPack& pack) {
    const std::string model = pack.get_string_or("tokenizer.ggml.model", "");
    if (model != "gpt2") {
        throw weights::GgufError("expected tokenizer.ggml.model == 'gpt2', got: " + model);
    }
    const auto& tokens = pack.get_string_array("tokenizer.ggml.tokens");
    std::vector<std::int32_t> token_types;
    if (pack.has_kv("tokenizer.ggml.token_type")) {
        token_types = pack.get_i32_array("tokenizer.ggml.token_type");
    }
    const auto& merges = pack.get_string_array("tokenizer.ggml.merges");
    const std::int32_t bos = pack.has_kv("tokenizer.ggml.bos_token_id")
                                 ? static_cast<std::int32_t>(pack.get_u32("tokenizer.ggml.bos_token_id"))
                                 : -1;
    const std::int32_t eos = pack.has_kv("tokenizer.ggml.eos_token_id")
                                 ? static_cast<std::int32_t>(pack.get_u32("tokenizer.ggml.eos_token_id"))
                                 : -1;
    const std::int32_t pad = pack.has_kv("tokenizer.ggml.padding_token_id")
                                 ? static_cast<std::int32_t>(pack.get_u32("tokenizer.ggml.padding_token_id"))
                                 : -1;
    const bool add_bos = pack.get_bool_or("tokenizer.ggml.add_bos_token", false);
    const std::string pre = pack.get_string_or("tokenizer.ggml.pre", "");
    return Qwen35Tokenizer(tokens, std::move(token_types), merges, bos, eos, pad, add_bos,
                           pre_tokenizer_from_name(pre));
}

std::vector<std::int32_t> Qwen35Tokenizer::encode(std::string_view text,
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

void Qwen35Tokenizer::encode_normal_segment(std::string_view segment,
                                            std::vector<std::int32_t>& out) const {
    std::size_t pos = 0;
    const bool include_marks = pre_tokenizer_ == PreTokenizer::Qwen4;
    while (pos < segment.size()) {
        const std::string_view piece = next_qwen35_piece(segment, pos, include_marks);
        if (!piece.empty()) {
            bpe_encode_piece(piece, out);
        }
    }
}

void Qwen35Tokenizer::bpe_encode_piece(std::string_view piece,
                                       std::vector<std::int32_t>& out) const {
    const auto& table = gpt2_table();

    // Fast path: check if the entire GPT-2 encoded piece is already a single
    // vocab token (qwen4's ignore_merges; kept for qwen35 too so its behavior
    // is unchanged).
    std::string whole;
    whole.reserve(piece.size() * 2);
    for (unsigned char b : piece) {
        whole.append(table.byte_to_utf8[b]);
    }
    if (const auto it = vocab_map_.find(whole); it != vocab_map_.end()) {
        out.push_back(it->second);
        return;
    }
    if (piece.size() == 1) {
        throw std::runtime_error("missing single-byte token in vocab");
    }

    struct Symbol {
        std::string text;
        int prev = -1;
        int next = -1;
        std::uint32_t version = 0;
        bool alive = true;
    };

    std::vector<Symbol> syms(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
        syms[i].text = table.byte_to_utf8[static_cast<unsigned char>(piece[i])];
        syms[i].prev = static_cast<int>(i) - 1;
        syms[i].next = (i + 1 < piece.size()) ? static_cast<int>(i + 1) : -1;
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
        if (!left.alive || !right.alive ||
            left.version != top.left_ver || right.version != top.right_ver ||
            left.next != top.right) {
            continue;
        }
        left.text.append(right.text);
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
        const auto it = vocab_map_.find(syms[idx].text);
        if (it == vocab_map_.end()) {
            throw std::runtime_error("BPE merged symbol missing from vocab: " + syms[idx].text);
        }
        out.push_back(it->second);
    }
}

std::string Qwen35Tokenizer::decode(std::span<const std::int32_t> token_ids,
                                    bool skip_special_tokens) const {
    const auto& table = gpt2_table();
    std::string out;
    for (std::int32_t id : token_ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size()) {
            throw std::out_of_range("token ID out of vocab range");
        }
        const std::int32_t tt = token_types_[id];
        if (skip_special_tokens &&
            (tt == static_cast<std::int32_t>(TokenType::Control) ||
             tt == static_cast<std::int32_t>(TokenType::Unused))) {
            continue;
        }
        const std::string& tok = tokens_[id];
        if (tt == static_cast<std::int32_t>(TokenType::Control) ||
            tt == static_cast<std::int32_t>(TokenType::UserDefined)) {
            out.append(tok);
            continue;
        }
        std::size_t pos = 0;
        while (pos < tok.size()) {
            const std::size_t prev_pos = pos;
            const std::uint32_t cp = next_utf8(tok, pos);
            if (const auto it = table.cp_to_byte.find(cp); it != table.cp_to_byte.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(tok.substr(prev_pos, pos - prev_pos));
            }
        }
    }
    return out;
}

std::int32_t Qwen35Tokenizer::token_to_id(std::string_view token) const {
    const auto it = vocab_map_.find(std::string(token));
    return it == vocab_map_.end() ? -1 : it->second;
}

std::string_view Qwen35Tokenizer::id_to_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= tokens_.size()) {
        return {};
    }
    return tokens_[id];
}

} // namespace m1infer::core
