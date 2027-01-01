#include <m1infer/core/expert_streamed_loader.hpp>
#include <m1infer/core/ram_resident_loader.hpp>
#include <m1infer/weights/file_io.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace m1infer::core {

namespace {

std::uint64_t align_up_u64(std::uint64_t v, std::uint64_t alignment) {
    return (v + alignment - 1) / alignment * alignment;
}

constexpr std::uint64_t kSlotAlign = 256;

struct LedgerHookState {
    MemoryLedger* ledger = nullptr;
    std::uint64_t slot_bytes = 0;
};

std::string format_rlim(rlim_t v) {
    return v == RLIM_INFINITY ? "unlimited" : std::to_string(v);
}

} // namespace

ExpertStreamedModelPool::~ExpertStreamedModelPool() {
    unload();
}

ExpertStreamedModelPool::ExpertStreamedModelPool(ExpertStreamedModelPool&& other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)),
      budget_(std::exchange(other.budget_, ExpertStreamedBudget{})),
      pack_(std::move(other.pack_)),
      dense_buffer_(std::move(other.dense_buffer_)),
      cache_buffer_(std::move(other.cache_buffer_)),
      ring_buffer_(std::move(other.ring_buffer_)),
      cache_(std::move(other.cache_)),
      streamer_(std::move(other.streamer_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      layer_layouts_(std::move(other.layer_layouts_)),
      slot_stride_(std::exchange(other.slot_stride_, 0)),
      gate_offset_(std::exchange(other.gate_offset_, 0)),
      up_offset_(std::exchange(other.up_offset_, 0)),
      down_offset_(std::exchange(other.down_offset_, 0)),
      pinned_reserved_(std::exchange(other.pinned_reserved_, 0)),
      staging_reserved_(std::exchange(other.staging_reserved_, 0)),
      munlock_fn_(std::exchange(other.munlock_fn_, {})),
      dense_mlocked_(std::exchange(other.dense_mlocked_, false)),
      dense_mlocked_bytes_(std::exchange(other.dense_mlocked_bytes_, 0)),
      soa_repack_enabled_(std::exchange(other.soa_repack_enabled_, false)),
      is_loaded_(std::exchange(other.is_loaded_, false)) {}

ExpertStreamedModelPool& ExpertStreamedModelPool::operator=(
    ExpertStreamedModelPool&& other) noexcept {
    if (this != &other) {
        unload();
        ledger_ = std::exchange(other.ledger_, nullptr);
        budget_ = std::exchange(other.budget_, ExpertStreamedBudget{});
        pack_ = std::move(other.pack_);
        dense_buffer_ = std::move(other.dense_buffer_);
        cache_buffer_ = std::move(other.cache_buffer_);
        ring_buffer_ = std::move(other.ring_buffer_);
        cache_ = std::move(other.cache_);
        streamer_ = std::move(other.streamer_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        layer_layouts_ = std::move(other.layer_layouts_);
        slot_stride_ = std::exchange(other.slot_stride_, 0);
        gate_offset_ = std::exchange(other.gate_offset_, 0);
        up_offset_ = std::exchange(other.up_offset_, 0);
        down_offset_ = std::exchange(other.down_offset_, 0);
        pinned_reserved_ = std::exchange(other.pinned_reserved_, 0);
        staging_reserved_ = std::exchange(other.staging_reserved_, 0);
        munlock_fn_ = std::exchange(other.munlock_fn_, {});
        dense_mlocked_ = std::exchange(other.dense_mlocked_, false);
        dense_mlocked_bytes_ = std::exchange(other.dense_mlocked_bytes_, 0);
        soa_repack_enabled_ = std::exchange(other.soa_repack_enabled_, false);
        is_loaded_ = std::exchange(other.is_loaded_, false);
    }
    return *this;
}

ExpertStreamedModelPool ExpertStreamedModelPool::load(const weights::WeightPack& pack,
                                                      MemoryLedger& ledger,
                                                      const ExpertStreamedLoadOptions& opts) {
    if (pack.expert_extents().empty()) {
        throw std::runtime_error(
            "ExpertStreamedModelPool: weight pack has no MoE expert extents");
    }
    const auto& first = pack.expert_extents().front();
    // Exclude trailing nextn/MTP layers (e.g. Qwen4 blk.40, Q5_K at 2.0625 MiB)
    // from trunk slot_stride sizing so they do not inflate the trunk Expert
    // Cache slot size. Trunk layers that differ in quant types/sizes
    // (e.g. Gemma-4-26B-A4B last layer) are still included, and all layers are
    // validated and recorded in layer_layouts_ below.
    std::uint32_t trunk_layers = pack.layer_count();
    const std::string arch = pack.get_string_or("general.architecture", "");
    if (!arch.empty()) {
        const std::string nextn_key = arch + ".nextn_predict_layers";
        const std::string block_key = arch + ".block_count";
        if (pack.has_kv(nextn_key)) {
            const std::uint32_t nextn = pack.get_u32(nextn_key);
            const std::uint32_t total =
                pack.has_kv(block_key) ? pack.get_u32(block_key) : pack.layer_count();
            if (nextn > 0 && nextn < total) {
                trunk_layers = total - nextn;
            }
        }
    }
    std::uint64_t max_payload = 0;
    for (const auto& e : pack.expert_extents()) {
        if (e.gate_offset + e.gate_size > e.payload_size ||
            e.down_offset + e.down_size > e.payload_size ||
            (!e.is_fused_gate_up && e.up_offset + e.up_size > e.payload_size)) {
            throw std::runtime_error(
                "ExpertStreamedModelPool: expert extent exceeds its payload");
        }
        if (e.is_fused_gate_up && (e.gate_size % 2u) != 0) {
            throw std::runtime_error(
                "ExpertStreamedModelPool: fused gate_up extent is not evenly splittable");
        }
        const std::uint64_t slot_need = pack.is_m1pack() ? e.aligned_size : e.payload_size;
        if (e.layer < trunk_layers) {
            max_payload = std::max(max_payload, slot_need);
        }
    }
    if (max_payload == 0) {
        for (const auto& e : pack.expert_extents()) {
            const std::uint64_t slot_need = pack.is_m1pack() ? e.aligned_size : e.payload_size;
            max_payload = std::max(max_payload, slot_need);
        }
    }
    const std::uint64_t slot_stride = align_up_u64(max_payload, kSlotAlign);
    // Per-layer layouts, validated uniform within each layer.
    std::vector<ExpertLayerLayout> layouts(pack.layer_count());
    std::vector<char> layout_seen(pack.layer_count(), 0);
    for (const auto& e : pack.expert_extents()) {
        if (e.layer >= layouts.size()) {
            layouts.resize(e.layer + 1);
            layout_seen.resize(e.layer + 1, 0);
        }
        ExpertLayerLayout lay;
        lay.gate_offset = e.gate_offset;
        lay.up_offset = e.is_fused_gate_up ? e.gate_offset + e.gate_size / 2u : e.up_offset;
        lay.down_offset = e.down_offset;
        lay.gate_size = e.is_fused_gate_up ? e.gate_size / 2u : e.gate_size;
        lay.up_size = e.is_fused_gate_up ? e.gate_size / 2u : e.up_size;
        lay.down_size = e.down_size;
        lay.gate_type = e.gate_type;
        lay.up_type = e.up_type;
        lay.down_type = e.down_type;
        lay.fused_gate_up = e.is_fused_gate_up;
        if (!layout_seen[e.layer]) {
            layouts[e.layer] = lay;
            layout_seen[e.layer] = 1;
        } else {
            const auto& prev = layouts[e.layer];
            if (prev.gate_offset != lay.gate_offset || prev.up_offset != lay.up_offset ||
                prev.down_offset != lay.down_offset || prev.gate_type != lay.gate_type ||
                prev.up_type != lay.up_type || prev.down_type != lay.down_type ||
                prev.fused_gate_up != lay.fused_gate_up) {
                throw std::runtime_error(
                    "ExpertStreamedModelPool: non-uniform expert layout within a layer");
            }
        }
    }

    // Packed dense-pool offsets (32-byte aligned, like the RAM-Resident pool).
    // Tensors the caller asked to skip (e.g. the streamed PLE table) get a
    // sentinel offset and consume neither pool bytes nor ledger budget.
    constexpr std::uint64_t kSkippedTensor = ~std::uint64_t{0};
    std::vector<std::uint64_t> offsets;
    offsets.reserve(pack.dense_tensors().size());
    std::uint64_t cursor = 0;
    for (const auto& t : pack.dense_tensors()) {
        if (opts.skip_dense_tensor && opts.skip_dense_tensor(t.name)) {
            offsets.push_back(kSkippedTensor);
            continue;
        }
        cursor = align_up_u64(cursor, kTensorPoolAlignment);
        offsets.push_back(cursor);
        cursor += t.byte_size;
    }

    const ExpertStreamedBudget budget = compute_expert_streamed_budget(
        ledger, cursor, slot_stride, pack.expert_count(), opts.scratch_bytes,
        opts.prefix_state_cap_bytes, opts.elastic_staging);
    const std::uint64_t capacity_bytes =
        opts.expert_cache_capacity_bytes_override > 0
            ? opts.expert_cache_capacity_bytes_override
            : budget.expert_cache_capacity_bytes;
    std::uint64_t capacity_slots = capacity_bytes / slot_stride;
    // The pool is a single MTLBuffer: stay under the device buffer-length
    // limit (8.88 GiB on M1), which is inside the ADR-0006 ~8.3-9.0 GiB
    // Expert Cache range.
    const std::uint64_t max_buffer = metal::max_buffer_length(nullptr);
    if (max_buffer > 0) {
        capacity_slots = std::min(capacity_slots, max_buffer / slot_stride);
    }
    if (capacity_slots == 0) {
        throw std::bad_alloc();
    }

    ExpertStreamedModelPool pool;
    pool.ledger_ = &ledger;
    pool.budget_ = budget;
    pool.pack_ = pack;
    pool.slot_stride_ = slot_stride;
    pool.gate_offset_ = first.gate_offset;
    pool.up_offset_ = layouts[first.layer].up_offset;
    pool.down_offset_ = first.down_offset;
    pool.layer_layouts_ = layouts;
    pool.soa_repack_enabled_ = opts.enable_soa_repack;

    bool reserved_weights = false;
    bool reserved_staging = false;
    try {
        if (budget.pinned_bytes > 0) {
            ledger.reserve(budget.pinned_bytes, LedgerCategory::Weights);
            reserved_weights = true;
            pool.pinned_reserved_ = budget.pinned_bytes;
        }
        if (budget.staging_ring_bytes > 0) {
            ledger.reserve(budget.staging_ring_bytes, LedgerCategory::Scratch);
            reserved_staging = true;
            pool.staging_reserved_ = budget.staging_ring_bytes;
        }

        pool.dense_buffer_ = metal::ZeroCopyBuffer(static_cast<std::size_t>(budget.pinned_bytes));
        // Create the large Expert Cache / staging ring Metal buffers before
        // touching dense pages with pread(): untouched vm_allocate-backed
        // buffers create reliably, and their pages become resident only as
        // experts stream in.
        pool.cache_buffer_ =
            metal::ZeroCopyBuffer(static_cast<std::size_t>(capacity_slots * slot_stride));
        if (!budget.elastic_staging && budget.staging_ring_bytes > 0) {
            pool.ring_buffer_ =
                metal::ZeroCopyBuffer(static_cast<std::size_t>(budget.staging_ring_bytes));
        }

        const int raw_fd = ::open(pack.path().c_str(), O_RDONLY);
        if (raw_fd < 0) {
            throw std::runtime_error("ExpertStreamedModelPool: failed to open " +
                                     pack.path().string());
        }
        struct ScopedFd {
            int fd = -1;
            ~ScopedFd() {
                if (fd >= 0) {
                    ::close(fd);
                }
            }
        } scoped{raw_fd};
        if (::fcntl(scoped.fd, F_NOCACHE, 1) != 0) {
            throw std::runtime_error("ExpertStreamedModelPool: fcntl(F_NOCACHE) failed");
        }

        auto* base = static_cast<std::uint8_t*>(pool.dense_buffer_.contents());
        pool.tensors_.reserve(pack.dense_tensors().size());
        pool.tensor_index_.reserve(pack.dense_tensors().size());
        for (std::size_t i = 0; i < pack.dense_tensors().size(); ++i) {
            const auto& desc = pack.dense_tensors()[i];
            if (offsets[i] == kSkippedTensor) continue;
            void* dst = base + offsets[i];
            if (desc.byte_size > 0) {
                weights::pread_exact_or_throw(scoped.fd, dst, desc.byte_size,
                                              desc.file_offset, "ExpertStreamedModelPool");
            }
            LoadedDenseTensorView view;
            view.descriptor = desc;
            view.buffer_offset = offsets[i];
            view.data = dst;
            pool.tensor_index_.emplace(desc.name, pool.tensors_.size());
            pool.tensors_.push_back(std::move(view));
        }

        // Best-effort mlock strictly after Memory Ledger accounting and after
        // dense pages are populated. Failure is non-fatal (e.g. RLIMIT_MEMLOCK).
        if (pool.dense_buffer_.valid() && pool.dense_buffer_.size() > 0) {
            const void* lock_addr = pool.dense_buffer_.contents();
            const std::size_t lock_bytes = pool.dense_buffer_.size();
            errno = 0;
            const int rc = opts.mlock_fn ? opts.mlock_fn(lock_addr, lock_bytes)
                                         : ::mlock(lock_addr, lock_bytes);
            if (rc == 0) {
                pool.dense_mlocked_ = true;
                pool.dense_mlocked_bytes_ = lock_bytes;
                pool.munlock_fn_ = opts.munlock_fn;
            } else {
                const int err = errno;
                std::string rlim_info = "unknown";
                struct rlimit rl{};
                if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
                    rlim_info = format_rlim(rl.rlim_cur) + "/" + format_rlim(rl.rlim_max);
                }
                std::ostringstream oss;
                oss << "m1infer: warning: best-effort mlock failed for pinned dense weights ("
                    << lock_bytes << " bytes, errno=" << err << " (" << std::strerror(err)
                    << "), RLIMIT_MEMLOCK=" << rlim_info << "); continuing unlocked";
                const std::string msg = oss.str();
                if (opts.log_fn) {
                    opts.log_fn(msg);
                } else {
                    std::fprintf(stderr, "%s\n", msg.c_str());
                }
            }
        }

        pool.cache_ = std::make_unique<ExpertCache>(capacity_slots * slot_stride, slot_stride);
        auto hook_state = std::make_shared<LedgerHookState>();
        hook_state->ledger = &ledger;
        hook_state->slot_bytes = slot_stride;
        pool.cache_->set_ledger_hooks(
            [hook_state]() {
                if (hook_state->ledger == nullptr) {
                    return true;
                }
                try {
                    hook_state->ledger->reserve(
                        static_cast<std::uint64_t>(page_align(hook_state->slot_bytes)),
                        LedgerCategory::Caches);
                    return true;
                } catch (const std::bad_alloc&) {
                    return false;
                }
            },
            [hook_state]() {
                if (hook_state->ledger != nullptr) {
                    hook_state->ledger->release(
                        static_cast<std::uint64_t>(page_align(hook_state->slot_bytes)),
                        LedgerCategory::Caches);
                }
            });
        // The hook state must die with the pool's ledger tracking: keep it
        // reachable through the cache hooks only (they own the shared_ptr).

        pool.streamer_ = std::make_unique<ExpertStreamer>(pack.path(), opts.io_workers);
        pool.is_loaded_ = true;
        return pool;
    } catch (...) {
        if (pool.cache_) {
            pool.cache_->clear();
        }
        pool.streamer_.reset();
        pool.cache_buffer_.release();
        pool.ring_buffer_.release();
        pool.unlock_dense();
        pool.dense_buffer_.release();
        if (reserved_staging) {
            ledger.release(budget.staging_ring_bytes, LedgerCategory::Scratch);
        }
        if (reserved_weights) {
            ledger.release(budget.pinned_bytes, LedgerCategory::Weights);
        }
        throw;
    }
}

void ExpertStreamedModelPool::unlock_dense() noexcept {
    if (!dense_mlocked_) {
        return;
    }
    if (dense_buffer_.valid() && dense_mlocked_bytes_ > 0) {
        const void* addr = dense_buffer_.contents();
        const std::size_t bytes = dense_mlocked_bytes_;
        const int rc = munlock_fn_ ? munlock_fn_(addr, bytes) : ::munlock(addr, bytes);
        (void)rc;
    }
    dense_mlocked_ = false;
    dense_mlocked_bytes_ = 0;
    munlock_fn_ = {};
}

void ExpertStreamedModelPool::unload() noexcept {
    if (!is_loaded_) {
        return;
    }
    // Stop writers before freeing any buffer they could target.
    streamer_.reset();
    if (cache_) {
        cache_->clear(); // releases per-slot ledger reservations via hooks
        cache_.reset();
    }
    cache_buffer_.release();
    ring_buffer_.release();
    unlock_dense();
    dense_buffer_.release();
    tensors_.clear();
    tensor_index_.clear();
    layer_layouts_.clear();
    if (ledger_ != nullptr) {
        if (staging_reserved_ > 0) {
            ledger_->release(staging_reserved_, LedgerCategory::Scratch);
        }
        if (pinned_reserved_ > 0) {
            ledger_->release(pinned_reserved_, LedgerCategory::Weights);
        }
    }
    ledger_ = nullptr;
    pinned_reserved_ = 0;
    staging_reserved_ = 0;
    budget_ = ExpertStreamedBudget{};
    is_loaded_ = false;
}

bool ExpertStreamedModelPool::trim_expert_cache(std::size_t bytes) {
    if (!is_loaded_ || !cache_) {
        return false;
    }
    return cache_->trim_bytes(bytes) > 0;
}

std::vector<ExpertRef> ExpertStreamedModelPool::hot_protected_entries(
    std::size_t max_entries) const {
    if (!is_loaded_ || !cache_) {
        return {};
    }
    return cache_->hot_protected_entries(max_entries);
}

std::size_t ExpertStreamedModelPool::warm_experts(std::span<const ExpertRef> experts) {
    if (!is_loaded_ || !cache_ || !streamer_ || experts.empty()) {
        return 0;
    }
    const std::size_t max_warm = cache_->capacity_slots();
    if (max_warm == 0) {
        return 0;
    }

    struct Candidate {
        std::uint64_t key = 0;
        const weights::ExpertExtent* ext = nullptr;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(std::min(experts.size(), max_warm));
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(std::min(experts.size(), max_warm));
    for (const auto& ref : experts) {
        if (candidates.size() >= max_warm) {
            break;
        }
        const auto* ext = pack_.find_expert(ref.layer, ref.expert_id);
        if (!ext || (pack_.is_m1pack() ? ext->aligned_size : ext->payload_size) > slot_stride_) {
            continue;
        }
        const std::uint64_t key = expert_key(ref.layer, ref.expert_id);
        if (cache_->contains(key) || !seen.insert(key).second) {
            continue;
        }
        candidates.push_back(Candidate{key, ext});
    }
    if (candidates.empty()) {
        return 0;
    }

    auto* cache_base = static_cast<std::uint8_t*>(cache_buffer_.contents());
    const bool is_m1pack = pack_.is_m1pack();
    std::vector<std::uint64_t> admitted_keys;
    admitted_keys.reserve(candidates.size());
    std::vector<std::pair<std::uint32_t, std::uint32_t>> admitted_layer_slots;
    admitted_layer_slots.reserve(candidates.size());
    std::vector<ExpertStreamer::Job> jobs;
    jobs.reserve(candidates.size() * (is_m1pack ? 1u : 3u));

    // Insert in reverse so candidates.front() (formerly MRU) ends up at MRU.
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        const auto slot = cache_->insert_warm(it->key);
        if (!slot.has_value()) {
            continue;
        }
        void* dst = cache_base + static_cast<std::size_t>(*slot) * slot_stride_;
        auto expert_jobs = expert_stream_jobs(*it->ext, is_m1pack, dst);
        jobs.insert(jobs.end(), expert_jobs.begin(), expert_jobs.end());
        admitted_keys.push_back(it->key);
        admitted_layer_slots.emplace_back(it->ext->layer, *slot);
    }
    if (admitted_keys.empty()) {
        return 0;
    }

    try {
        // SoA repacking runs on the finishing I/O worker (#362); wait()
        // blocks until the callback has finished before any slot is read.
        auto batch = streamer_->submit(
            std::move(jobs), false,
            [this, slots = admitted_layer_slots](bool ok) mutable {
                if (!ok || !soa_repack_enabled_) return;
                for (const auto& [layer, slot] : slots) {
                    (void)repack_expert_slot_soa(layer, slot);
                }
            });
        batch.wait();
    } catch (...) {
        for (const std::uint64_t key : admitted_keys) {
            (void)cache_->evict_key(key);
        }
        return 0;
    }
    return admitted_keys.size();
}

bool ExpertStreamedModelPool::layer_uses_iq4_nl(std::uint32_t layer) const {
    if (layer >= layer_layouts_.size()) {
        return false;
    }
    const auto& lay = layer_layouts_[layer];
    return lay.gate_type == weights::GgmlType::IQ4_NL ||
           lay.up_type == weights::GgmlType::IQ4_NL ||
           lay.down_type == weights::GgmlType::IQ4_NL;
}

bool ExpertStreamedModelPool::layer_uses_iq4_xs(std::uint32_t layer) const {
    if (layer >= layer_layouts_.size()) {
        return false;
    }
    const auto& lay = layer_layouts_[layer];
    return lay.gate_type == weights::GgmlType::IQ4_XS ||
           lay.up_type == weights::GgmlType::IQ4_XS ||
           lay.down_type == weights::GgmlType::IQ4_XS;
}

bool ExpertStreamedModelPool::repack_slot_ptr_soa(std::uint32_t layer,
                                                  std::uint8_t* slot_ptr) const {
    if (slot_ptr == nullptr || layer >= layer_layouts_.size()) {
        return false;
    }
    const auto& lay = layer_layouts_[layer];
    // Reuse scratch buffer per thread so every miss avoids a 1.7 MiB heap
    // allocation + page fault + munmap round trip on macOS.
    thread_local std::vector<std::uint8_t> scratch;
    auto repack_one = [&](weights::GgmlType type, std::uint32_t off, std::uint32_t sz) -> bool {
        if (sz == 0) {
            return false;
        }
        if (type == weights::GgmlType::IQ4_NL) {
            repack_iq4_nl_slot_matrix_in_place(slot_ptr + off, sz, scratch);
            return true;
        }
        if (type == weights::GgmlType::IQ4_XS) {
            repack_iq4_xs_slot_matrix_in_place(slot_ptr + off, sz, scratch);
            return true;
        }
        return false;
    };
    bool repacked = false;
    repacked |= repack_one(lay.gate_type, lay.gate_offset, lay.gate_size);
    repacked |= repack_one(lay.up_type, lay.up_offset, lay.up_size);
    repacked |= repack_one(lay.down_type, lay.down_offset, lay.down_size);
    return repacked;
}

bool ExpertStreamedModelPool::repack_expert_slot_soa(std::uint32_t layer,
                                                     std::uint32_t slot) const {
    if (!is_loaded_ || !cache_ || layer >= layer_layouts_.size() ||
        slot >= cache_->capacity_slots()) {
        return false;
    }
    auto* slot_ptr = static_cast<std::uint8_t*>(cache_buffer_.contents()) +
                     static_cast<std::size_t>(slot) * slot_stride_;
    return repack_slot_ptr_soa(layer, slot_ptr);
}

bool ExpertStreamedModelPool::repack_staging_slot_soa(std::uint32_t layer,
                                                      std::uint32_t slot,
                                                      std::uint64_t side_offset_bytes) const {
    if (!is_loaded_ || layer >= layer_layouts_.size()) {
        return false;
    }
    const auto& ring = staging_ring_buffer();
    const std::uint64_t off =
        side_offset_bytes + static_cast<std::uint64_t>(slot) * slot_stride_;
    if (off + slot_stride_ > ring.size()) {
        return false;
    }
    auto* slot_ptr = static_cast<std::uint8_t*>(ring.contents()) + off;
    return repack_slot_ptr_soa(layer, slot_ptr);
}

bool ExpertStreamedModelPool::repack_expert_slot_aos(std::uint32_t layer,
                                                     std::uint32_t slot) const {
    if (!is_loaded_ || !cache_ || layer >= layer_layouts_.size() ||
        slot >= cache_->capacity_slots()) {
        return false;
    }
    const auto& lay = layer_layouts_[layer];
    auto* slot_ptr = static_cast<std::uint8_t*>(cache_buffer_.contents()) +
                     static_cast<std::size_t>(slot) * slot_stride_;
    // Reuse scratch buffer per thread so every miss avoids a 1.7 MiB heap
    // allocation + page fault + munmap round trip on macOS.
    thread_local std::vector<std::uint8_t> scratch;
    auto inverse_one = [&](weights::GgmlType type, std::uint32_t off, std::uint32_t sz) -> bool {
        if (sz == 0) {
            return false;
        }
        if (type == weights::GgmlType::IQ4_NL) {
            if ((sz % kIq4NlBlockBytes) != 0) {
                throw std::invalid_argument(
                    "repack_expert_slot_aos: byte_size must be a multiple of 18");
            }
            if (scratch.size() < sz) {
                scratch.resize(sz);
            }
            repack_iq4_nl_soa_to_aos(slot_ptr + off, scratch.data(), sz / kIq4NlBlockBytes);
            std::memcpy(slot_ptr + off, scratch.data(), sz);
            return true;
        }
        if (type == weights::GgmlType::IQ4_XS) {
            if ((sz % kIq4XsBlockBytes) != 0) {
                throw std::invalid_argument(
                    "repack_expert_slot_aos: byte_size must be a multiple of 136");
            }
            if (scratch.size() < sz) {
                scratch.resize(sz);
            }
            repack_iq4_xs_soa_to_aos(slot_ptr + off, scratch.data(), sz / kIq4XsBlockBytes);
            std::memcpy(slot_ptr + off, scratch.data(), sz);
            return true;
        }
        return false;
    };
    bool repacked = false;
    repacked |= inverse_one(lay.gate_type, lay.gate_offset, lay.gate_size);
    repacked |= inverse_one(lay.up_type, lay.up_offset, lay.up_size);
    repacked |= inverse_one(lay.down_type, lay.down_offset, lay.down_size);
    return repacked;
}

std::uint64_t ExpertStreamedModelPool::resident_bytes() const {
    if (!is_loaded_) {
        return 0;
    }
    return pinned_reserved_ + staging_reserved_ +
           page_align(cache_ ? cache_->resident_bytes() : 0);
}

ExpertLayerLayout ExpertStreamedModelPool::expert_layout(std::uint32_t layer) const {
    if (layer >= layer_layouts_.size()) {
        throw std::out_of_range("ExpertStreamedModelPool: no expert layout for layer " +
                                std::to_string(layer));
    }
    return layer_layouts_[layer];
}

const LoadedDenseTensorView* ExpertStreamedModelPool::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(std::string(name));
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

} // namespace m1infer::core
