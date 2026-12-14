#include "prefix_store.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unistd.h>

namespace proto {

uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void PrefixTreeAndStore::reset(const std::string& model_id,
                               uint64_t bytes_per_kv_page,
                               uint64_t checkpoint_bytes) {
    model_id_ = model_id;
    bytes_per_kv_page_ = bytes_per_kv_page;
    checkpoint_bytes_ = checkpoint_bytes;
    clear_ram();
}

void PrefixTreeAndStore::clear_ram() {
    root_ = std::make_unique<RadixNode>();
    kv_pages_.clear();
    stored_sequences_.clear();
}

void PrefixTreeAndStore::insert_prefix(const std::vector<int32_t>& tokens,
                                       const void* ssm_state_src,
                                       uint64_t ssm_state_bytes) {
    stored_sequences_.push_back(tokens);
    RadixNode* cur = root_.get();
    size_t pos = 0;
    while (pos < tokens.size()) {
        size_t chunk = std::min<size_t>(kKvPageTokens, tokens.size() - pos);
        int32_t key = tokens[pos];
        auto it = cur->children.find(key);
        if (it == cur->children.end()) {
            auto child = std::make_unique<RadixNode>();
            child->tokens.assign(tokens.begin() + pos, tokens.begin() + pos + chunk);
            child->physical_page = static_cast<uint32_t>(kv_pages_.size());
            AlignedBuf page_buf(bytes_per_kv_page_);
            // Deterministic fill representing Q8_0 KV payload for integrity checks
            std::memset(page_buf.ptr, static_cast<int>((child->physical_page + 1) & 0xFF),
                        page_buf.size);
            kv_pages_.push_back(std::move(page_buf));
            cur = cur->children.emplace(key, std::move(child)).first->second.get();
            pos += chunk;
        } else {
            RadixNode* child = it->second.get();
            size_t lcp = 0;
            while (lcp < child->tokens.size() && lcp < chunk &&
                   child->tokens[lcp] == tokens[pos + lcp]) {
                ++lcp;
            }
            if (lcp == child->tokens.size()) {
                cur = child;
                pos += lcp;
            } else {
                // Split edge at lcp
                auto split_child = std::make_unique<RadixNode>();
                split_child->tokens.assign(child->tokens.begin(), child->tokens.begin() + lcp);
                split_child->physical_page = child->physical_page;

                child->tokens.erase(child->tokens.begin(), child->tokens.begin() + lcp);
                int32_t old_rem_key = child->tokens[0];
                split_child->children[old_rem_key] = std::move(it->second);
                it->second = std::move(split_child);
                cur = it->second.get();
                pos += lcp;
            }
        }
    }

    if (ssm_state_src && ssm_state_bytes > 0) {
        auto cp = std::make_shared<PrefixCheckpoint>();
        cp->token_pos = static_cast<uint32_t>(tokens.size());
        cp->payload_bytes = ssm_state_bytes;
        cp->payload.allocate(ssm_state_bytes);
        std::memcpy(cp->payload.ptr, ssm_state_src, ssm_state_bytes);
        cp->fnv1a_hash = fnv1a_64(cp->payload.ptr, ssm_state_bytes);
        cur->checkpoint = std::move(cp);
    }
}

PrefixMatch PrefixTreeAndStore::lookup(const std::vector<int32_t>& tokens) const {
    PrefixMatch res;
    const RadixNode* cur = root_.get();
    size_t pos = 0;
    while (pos < tokens.size()) {
        auto it = cur->children.find(tokens[pos]);
        if (it == cur->children.end()) break;
        const RadixNode* child = it->second.get();
        size_t lcp = 0;
        while (lcp < child->tokens.size() && pos + lcp < tokens.size() &&
               child->tokens[lcp] == tokens[pos + lcp]) {
            ++lcp;
        }
        if (lcp == 0) break;
        res.pages.push_back(KvPageRef{child->physical_page, static_cast<uint32_t>(lcp)});
        pos += lcp;
        res.matched_tokens = static_cast<uint32_t>(pos);
        if (lcp == child->tokens.size() && child->checkpoint) {
            res.checkpoint = child->checkpoint.get();
            res.checkpoint_token_pos = child->checkpoint->token_pos;
        }
        if (lcp < child->tokens.size()) break;
        cur = child;
    }
    return res;
}

struct StoreHeader {
    char magic[8];
    uint64_t bytes_per_kv_page;
    uint64_t checkpoint_bytes;
    uint64_t num_pages;
    uint64_t num_seqs;
    uint64_t checkpoint_hash;
};

bool PrefixTreeAndStore::flush_to_nvme(const std::string& store_path,
                                       double& out_ms,
                                       uint64_t& out_bytes) {
    auto t0 = std::chrono::steady_clock::now();
    int fd = open_nocache(store_path, true);
    if (fd < 0) return false;

    // Locate latest checkpoint
    const PrefixCheckpoint* latest_cp = nullptr;
    if (!stored_sequences_.empty()) {
        auto m = lookup(stored_sequences_.back());
        latest_cp = m.checkpoint;
    }

    uint64_t total_pages_bytes = kv_pages_.size() * align_up_16k(bytes_per_kv_page_);
    uint64_t cp_aligned = latest_cp ? align_up_16k(latest_cp->payload_bytes) : 0;
    uint64_t header_aligned = kPageAlign;
    uint64_t total_bytes = header_aligned + total_pages_bytes + cp_aligned;

    StoreHeader hdr{};
    std::memcpy(hdr.magic, "M1PREFIX", 8);
    hdr.bytes_per_kv_page = bytes_per_kv_page_;
    hdr.checkpoint_bytes = latest_cp ? latest_cp->payload_bytes : 0;
    hdr.num_pages = kv_pages_.size();
    hdr.num_seqs = stored_sequences_.size();
    hdr.checkpoint_hash = latest_cp ? latest_cp->fnv1a_hash : 0;

    AlignedBuf hdr_buf(header_aligned);
    std::memset(hdr_buf.ptr, 0, hdr_buf.aligned);
    std::memcpy(hdr_buf.ptr, &hdr, sizeof(hdr));
    if (!pwrite_exact(fd, hdr_buf.ptr, header_aligned, 0)) {
        ::close(fd);
        return false;
    }

    uint64_t off = header_aligned;
    for (const auto& pg : kv_pages_) {
        if (!pwrite_exact(fd, pg.ptr, pg.aligned, off)) {
            ::close(fd);
            return false;
        }
        off += pg.aligned;
    }
    if (latest_cp) {
        if (!pwrite_exact(fd, latest_cp->payload.ptr, latest_cp->payload.aligned, off)) {
            ::close(fd);
            return false;
        }
    }
    ::close(fd);

    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_bytes = total_bytes;
    return true;
}

bool PrefixTreeAndStore::restore_from_nvme(const std::string& store_path,
                                           double& out_ms,
                                           uint64_t& out_bytes) {
    auto t0 = std::chrono::steady_clock::now();
    int fd = open_nocache(store_path, false);
    if (fd < 0) return false;

    AlignedBuf hdr_buf(kPageAlign);
    if (!pread_exact(fd, hdr_buf.ptr, kPageAlign, 0)) {
        ::close(fd);
        return false;
    }
    StoreHeader hdr{};
    std::memcpy(&hdr, hdr_buf.ptr, sizeof(hdr));
    if (std::memcmp(hdr.magic, "M1PREFIX", 8) != 0) {
        ::close(fd);
        return false;
    }

    uint64_t page_stride = align_up_16k(hdr.bytes_per_kv_page);
    kv_pages_.clear();
    kv_pages_.reserve(hdr.num_pages);
    uint64_t off = kPageAlign;
    for (uint64_t i = 0; i < hdr.num_pages; ++i) {
        AlignedBuf pg(hdr.bytes_per_kv_page);
        if (!pread_exact(fd, pg.ptr, pg.aligned, off)) {
            ::close(fd);
            return false;
        }
        kv_pages_.push_back(std::move(pg));
        off += page_stride;
    }

    uint64_t cp_aligned = align_up_16k(hdr.checkpoint_bytes);
    if (hdr.checkpoint_bytes > 0) {
        AlignedBuf cp_buf(hdr.checkpoint_bytes);
        if (!pread_exact(fd, cp_buf.ptr, cp_buf.aligned, off)) {
            ::close(fd);
            return false;
        }
        uint64_t h = fnv1a_64(cp_buf.ptr, hdr.checkpoint_bytes);
        if (h != hdr.checkpoint_hash) {
            ::close(fd);
            return false;
        }
        // Attach restored checkpoint to root's last branch if present
        if (!stored_sequences_.empty()) {
            insert_prefix(stored_sequences_.back(), cp_buf.ptr, hdr.checkpoint_bytes);
        }
    }
    ::close(fd);

    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_bytes = kPageAlign + hdr.num_pages * page_stride + cp_aligned;
    return true;
}

uint64_t PrefixTreeAndStore::ram_bytes() const {
    uint64_t total = 0;
    for (const auto& p : kv_pages_) total += p.aligned;
    return total;
}

} // namespace proto
