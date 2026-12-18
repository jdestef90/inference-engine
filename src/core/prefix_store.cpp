#include <m1infer/core/prefix_store.hpp>
#include <m1infer/weights/xxhash64.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace m1infer::core {

namespace {

constexpr char kSegmentMagic[4] = {'M', '1', 'P', 'S'};
constexpr char kManifestMagic[4] = {'M', '1', 'P', 'M'};
constexpr std::uint64_t kHashChainSeed = 0x9E3779B97F4A7C15ULL;

#pragma pack(push, 1)
struct SegmentHeader {
    char magic[4];
    std::uint32_t format_version;
    std::uint64_t model_fingerprint;
    std::uint32_t cache_format_version;
    std::uint32_t kv_quant;
    std::uint32_t page_tokens;
    std::uint32_t num_kv_layers;
    std::uint32_t num_opaque_layers;
    std::uint32_t token_count;
    std::uint32_t num_pages;
    std::uint32_t has_checkpoint;
    std::uint32_t checkpoint_kind;
    std::uint32_t checkpoint_token_pos;
    std::uint64_t kv_page_bytes_per_layer;
    std::uint64_t token_hash_chain;
    std::uint64_t branch_id;
    std::uint64_t cp_accounted_bytes;
    std::uint64_t data_region_offset;
    std::uint64_t total_file_size;
    std::uint64_t header_xxhash64;
};

struct SliceDesc {
    std::uint64_t file_offset;
    std::uint64_t byte_size;
    std::uint64_t aligned_size;
    std::uint64_t payload_xxhash64;
};

struct ManifestHeader {
    char magic[4];
    std::uint32_t format_version;
    std::uint64_t entry_count;
    std::uint64_t next_segment_id;
    std::uint64_t lru_clock;
    std::uint64_t manifest_xxhash64;
};

struct ManifestEntry {
    std::uint64_t segment_id;
    std::uint64_t model_fingerprint;
    std::uint32_t cache_format_version;
    std::uint32_t kv_quant;
    std::uint32_t page_tokens;
    std::uint32_t num_kv_layers;
    std::uint32_t num_opaque_layers;
    std::uint32_t token_count;
    std::uint32_t num_pages;
    std::uint32_t has_checkpoint;
    std::uint32_t checkpoint_kind;
    std::uint32_t reserved;
    std::uint64_t kv_page_bytes_per_layer;
    std::uint64_t token_hash_chain;
    std::uint64_t branch_id;
    std::uint64_t total_file_size;
    std::uint64_t last_access_seq;
};
#pragma pack(pop)

static_assert(std::is_trivially_copyable_v<SegmentHeader>);
static_assert(std::is_trivially_copyable_v<SliceDesc>);
static_assert(std::is_trivially_copyable_v<ManifestHeader>);
static_assert(std::is_trivially_copyable_v<ManifestEntry>);
static_assert(offsetof(SegmentHeader, data_region_offset) == 88);

std::uint64_t align_up(std::uint64_t v, std::uint64_t alignment) {
    return ((v + alignment - 1) / alignment) * alignment;
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

bool pwrite_exact(int fd, const void* src, std::size_t n_bytes, std::uint64_t offset) {
    const auto* p = static_cast<const std::uint8_t*>(src);
    std::size_t done = 0;
    while (done < n_bytes) {
        const ssize_t w = ::pwrite(fd, p + done, n_bytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) {
            return false;
        }
        done += static_cast<std::size_t>(w);
    }
    return true;
}

bool pread_exact(int fd, void* dst, std::size_t n_bytes, std::uint64_t offset) {
    auto* p = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd, p + done, n_bytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += static_cast<std::size_t>(r);
    }
    return true;
}

void fsync_dir_best_effort(const std::filesystem::path& dir) {
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
}

void set_nocache(int fd, bool enable) {
#ifdef F_NOCACHE
    if (enable) {
        (void)::fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)fd;
    (void)enable;
#endif
}

std::string format_segment_filename(std::uint64_t segment_id) {
    std::ostringstream oss;
    oss << "seg_" << std::hex << std::setw(16) << std::setfill('0') << segment_id << ".m1seg";
    return oss.str();
}

ManifestEntry to_manifest_entry(const PrefixStoreSegmentMeta& m) {
    ManifestEntry e{};
    e.segment_id = m.segment_id;
    e.model_fingerprint = m.scope.model_file_fingerprint;
    e.cache_format_version = m.scope.cache_format_version;
    e.kv_quant = static_cast<std::uint32_t>(m.scope.kv_quant);
    e.page_tokens = m.scope.page_tokens;
    e.num_kv_layers = m.scope.num_kv_layers;
    e.num_opaque_layers = m.scope.num_opaque_layers;
    e.token_count = m.token_count;
    e.num_pages = m.num_pages;
    e.has_checkpoint = m.has_checkpoint ? 1u : 0u;
    e.checkpoint_kind = static_cast<std::uint32_t>(m.checkpoint_kind);
    e.kv_page_bytes_per_layer = m.scope.kv_page_bytes_per_layer;
    e.token_hash_chain = m.token_hash_chain;
    e.branch_id = m.branch_id;
    e.total_file_size = m.total_file_size;
    e.last_access_seq = m.last_access_seq;
    return e;
}

PrefixStoreSegmentMeta from_manifest_entry(const ManifestEntry& e) {
    PrefixStoreSegmentMeta m;
    m.segment_id = e.segment_id;
    m.scope.model_file_fingerprint = e.model_fingerprint;
    m.scope.cache_format_version = e.cache_format_version;
    m.scope.kv_quant = static_cast<PrefixKvQuant>(e.kv_quant);
    m.scope.page_tokens = e.page_tokens;
    m.scope.num_kv_layers = e.num_kv_layers;
    m.scope.num_opaque_layers = e.num_opaque_layers;
    m.scope.kv_page_bytes_per_layer = e.kv_page_bytes_per_layer;
    m.token_count = e.token_count;
    m.num_pages = e.num_pages;
    m.token_hash_chain = e.token_hash_chain;
    m.has_checkpoint = (e.has_checkpoint != 0);
    m.checkpoint_kind = static_cast<CheckpointKind>(e.checkpoint_kind);
    m.branch_id = e.branch_id;
    m.total_file_size = e.total_file_size;
    m.last_access_seq = e.last_access_seq;
    return m;
}

struct PageRun {
    std::uint32_t first_pid = 0;
    std::uint32_t count = 0;
};

std::vector<PageRun> coalesce_page_runs(std::span<const std::uint32_t> pids) {
    std::vector<PageRun> runs;
    for (std::uint32_t pid : pids) {
        if (!runs.empty() && runs.back().first_pid + runs.back().count == pid) {
            runs.back().count += 1;
        } else {
            runs.push_back({pid, 1});
        }
    }
    return runs;
}

template <typename Fn>
bool run_parallel_slices(std::uint32_t total_slices,
                         std::uint32_t io_threads,
                         Fn&& fn) {
    if (io_threads > 1 && total_slices >= 2) {
        const std::uint32_t n_threads = std::min<std::uint32_t>(io_threads, total_slices);
        std::atomic<std::uint32_t> next_idx{0};
        std::atomic<bool> any_err{false};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (std::uint32_t t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                while (!any_err.load(std::memory_order_relaxed)) {
                    const std::uint32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= total_slices) break;
                    if (!fn(idx)) {
                        any_err.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        return !any_err.load();
    }
    for (std::uint32_t idx = 0; idx < total_slices; ++idx) {
        if (!fn(idx)) {
            return false;
        }
    }
    return true;
}

} // namespace

struct PrefixStore::Impl {
    PrefixStoreConfig cfg;
    mutable std::mutex mu;
    std::vector<PrefixStoreSegmentMeta> entries;
    std::uint64_t next_segment_id = 1;
    std::uint64_t lru_clock = 0;
    bool manifest_dirty = false;
    PrefixStoreStats stats;
    std::unordered_map<std::uint64_t, std::uint32_t> pinned_segments;

    // Expert-streaming pause & async write-behind state
    std::atomic<bool> expert_streaming_busy{false};
    mutable std::mutex hook_mu;
    std::function<bool()> expert_streaming_busy_hook;

    std::mutex async_mu;
    std::condition_variable async_cv;
    std::condition_variable async_idle_cv;
    std::deque<OwnedPrefixPayload> async_queue;
    std::uint64_t async_queue_bytes = 0;
    std::uint64_t async_busy_bytes = 0;
    bool stopping = false;
    bool async_busy = false;
    std::thread async_thread;

    // Owned bytes of one write-behind payload (KV page copies + checkpoint).
    static std::uint64_t payload_bytes(const OwnedPrefixPayload& p) {
        std::uint64_t total = static_cast<std::uint64_t>(p.tokens.size()) * sizeof(std::int32_t);
        for (const auto& b : p.k_pages) total += b.size();
        for (const auto& b : p.v_pages) total += b.size();
        for (const auto& b : p.checkpoint.layer_blobs) total += b.size();
        return total;
    }

    explicit Impl(PrefixStoreConfig c) : cfg(std::move(c)) {
        if (cfg.store_dir.empty()) {
            cfg.store_dir = PrefixStore::default_store_dir();
        }
        if (cfg.io_threads == 0) {
            cfg.io_threads = 1;
        }
        if (cfg.async_write_chunk_bytes == 0) {
            cfg.async_write_chunk_bytes = 1024ULL * 1024ULL;
        }
        stats.max_disk_bytes = cfg.max_bytes;

        std::filesystem::create_directories(cfg.store_dir);
        cleanup_temp_files();
        load_manifest();
        {
            std::lock_guard<std::mutex> lk(mu);
            enforce_quota_locked();
        }
        async_thread = std::thread([this]() { async_worker_loop(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(async_mu);
            stopping = true;
        }
        async_cv.notify_all();
        if (async_thread.joinable()) {
            async_thread.join();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (manifest_dirty) {
            persist_manifest_locked();
        }
    }

    bool check_busy() const {
        if (expert_streaming_busy.load(std::memory_order_acquire)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(hook_mu);
        if (expert_streaming_busy_hook && expert_streaming_busy_hook()) {
            return true;
        }
        return false;
    }

    void cleanup_temp_files() {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(cfg.store_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const auto name = entry.path().filename().string();
            if (name.ends_with(".tmp")) {
                std::filesystem::remove(entry.path(), ec);
            }
        }
    }

    std::filesystem::path seg_path(std::uint64_t id) const {
        return cfg.store_dir / format_segment_filename(id);
    }

    std::filesystem::path man_path() const {
        return cfg.store_dir / "manifest.m1man";
    }

    void persist_manifest_locked() {
        const auto mp = man_path();
        const auto tmp = cfg.store_dir / "manifest.m1man.tmp";

        ManifestHeader hdr{};
        std::memcpy(hdr.magic, kManifestMagic, 4);
        hdr.format_version = kPrefixStoreFormatVersion;
        hdr.entry_count = entries.size();
        hdr.next_segment_id = next_segment_id;
        hdr.lru_clock = lru_clock;
        hdr.manifest_xxhash64 = 0;

        std::vector<ManifestEntry> raw_entries;
        raw_entries.reserve(entries.size());
        for (const auto& m : entries) {
            raw_entries.push_back(to_manifest_entry(m));
        }

        weights::XxHash64 hasher;
        hasher.update(&hdr, sizeof(hdr));
        if (!raw_entries.empty()) {
            hasher.update(raw_entries.data(), raw_entries.size() * sizeof(ManifestEntry));
        }
        hdr.manifest_xxhash64 = hasher.digest();

        ScopedFd fd(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (fd.fd < 0) {
            throw std::runtime_error("PrefixStore: failed to open manifest tmp for writing");
        }
        if (!pwrite_exact(fd.fd, &hdr, sizeof(hdr), 0)) {
            throw std::runtime_error("PrefixStore: failed to write manifest header");
        }
        if (!raw_entries.empty()) {
            if (!pwrite_exact(fd.fd, raw_entries.data(),
                              raw_entries.size() * sizeof(ManifestEntry), sizeof(hdr))) {
                throw std::runtime_error("PrefixStore: failed to write manifest entries");
            }
        }
        ::fsync(fd.fd);
        ::close(fd.fd);
        fd.fd = -1;

        std::filesystem::rename(tmp, mp);
        fsync_dir_best_effort(cfg.store_dir);
        manifest_dirty = false;
    }

    void load_manifest() {
        const auto mp = man_path();
        std::error_code ec;
        if (!std::filesystem::exists(mp, ec)) {
            return;
        }

        const auto fsize = std::filesystem::file_size(mp, ec);
        if (ec || fsize < sizeof(ManifestHeader)) {
            handle_corrupt_manifest();
            return;
        }

        std::vector<std::uint8_t> buf(fsize);
        {
            ScopedFd fd(::open(mp.c_str(), O_RDONLY));
            if (fd.fd < 0 || !pread_exact(fd.fd, buf.data(), fsize, 0)) {
                handle_corrupt_manifest();
                return;
            }
        }

        ManifestHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kManifestMagic, 4) != 0 ||
            hdr.format_version != kPrefixStoreFormatVersion) {
            handle_corrupt_manifest();
            return;
        }
        const std::uint64_t expected_size =
            sizeof(ManifestHeader) + hdr.entry_count * sizeof(ManifestEntry);
        if (expected_size != fsize) {
            handle_corrupt_manifest();
            return;
        }

        const std::uint64_t stored_hash = hdr.manifest_xxhash64;
        hdr.manifest_xxhash64 = 0;
        weights::XxHash64 hasher;
        hasher.update(&hdr, sizeof(hdr));
        if (hdr.entry_count > 0) {
            hasher.update(buf.data() + sizeof(ManifestHeader),
                          hdr.entry_count * sizeof(ManifestEntry));
        }
        if (hasher.digest() != stored_hash) {
            handle_corrupt_manifest();
            return;
        }

        entries.clear();
        std::unordered_set<std::string> live_files;
        bool pruned = false;
        std::uint64_t disk_bytes = 0;
        for (std::uint64_t i = 0; i < hdr.entry_count; ++i) {
            ManifestEntry me{};
            std::memcpy(&me, buf.data() + sizeof(ManifestHeader) + i * sizeof(ManifestEntry),
                        sizeof(me));
            auto meta = from_manifest_entry(me);
            const auto sp = seg_path(meta.segment_id);
            if (!std::filesystem::exists(sp, ec)) {
                pruned = true;
                stats.corruptions_detected += 1;
                continue;
            }
            live_files.insert(sp.filename().string());
            disk_bytes += meta.total_file_size;
            entries.push_back(meta);
        }

        // Remove any orphaned .m1seg files not referenced by the manifest.
        for (const auto& de : std::filesystem::directory_iterator(cfg.store_dir, ec)) {
            if (!de.is_regular_file()) continue;
            const auto fname = de.path().filename().string();
            if (fname.ends_with(".m1seg") && !live_files.contains(fname)) {
                std::filesystem::remove(de.path(), ec);
            }
        }

        next_segment_id = std::max<std::uint64_t>(1, hdr.next_segment_id);
        lru_clock = hdr.lru_clock;
        stats.total_disk_bytes = disk_bytes;
        stats.segment_count = static_cast<std::uint32_t>(entries.size());

        if (pruned) {
            std::lock_guard<std::mutex> lk(mu);
            persist_manifest_locked();
        }
    }

    void handle_corrupt_manifest() {
        std::error_code ec;
        std::filesystem::remove(man_path(), ec);
        for (const auto& de : std::filesystem::directory_iterator(cfg.store_dir, ec)) {
            if (!de.is_regular_file()) continue;
            const auto fname = de.path().filename().string();
            if (fname.ends_with(".m1seg")) {
                std::filesystem::remove(de.path(), ec);
            }
        }
        entries.clear();
        stats.total_disk_bytes = 0;
        stats.segment_count = 0;
        stats.corruptions_detected += 1;
    }

    void recompute_disk_totals_locked() {
        std::uint64_t sum = 0;
        for (const auto& e : entries) {
            sum += e.total_file_size;
        }
        stats.total_disk_bytes = sum;
        stats.segment_count = static_cast<std::uint32_t>(entries.size());
    }

    void enforce_quota_locked() {
        recompute_disk_totals_locked();
        bool evicted = false;
        while (stats.total_disk_bytes > cfg.max_bytes && !entries.empty()) {
            std::size_t victim_idx = entries.size();
            std::uint64_t oldest_seq = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t i = 0; i < entries.size(); ++i) {
                if (pinned_segments.contains(entries[i].segment_id)) {
                    continue;
                }
                if (entries[i].last_access_seq < oldest_seq) {
                    oldest_seq = entries[i].last_access_seq;
                    victim_idx = i;
                }
            }
            if (victim_idx == entries.size()) {
                break; // All remaining segments are pinned for active restores.
            }
            const auto victim_id = entries[victim_idx].segment_id;
            std::error_code ec;
            std::filesystem::remove(seg_path(victim_id), ec);
            entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim_idx));
            stats.disk_evictions += 1;
            evicted = true;
            recompute_disk_totals_locked();
        }
        if (evicted) {
            persist_manifest_locked();
        }
    }

    void insert_and_persist_entry_locked(PrefixStoreSegmentMeta& meta, bool is_sync) {
        meta.last_access_seq = ++lru_clock;
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->scope == meta.scope &&
                it->token_count == meta.token_count &&
                it->token_hash_chain == meta.token_hash_chain) {
                std::error_code ec;
                std::filesystem::remove(seg_path(it->segment_id), ec);
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
        entries.push_back(meta);
        if (is_sync) {
            stats.sync_flushes += 1;
        } else {
            stats.async_completed += 1;
        }
        enforce_quota_locked();
        persist_manifest_locked();
    }

    bool write_throttled_blob(int fd,
                              const std::vector<std::uint8_t>& buf,
                              std::uint64_t file_offset,
                              std::size_t max_chunk,
                              bool throttled_async,
                              std::uint64_t& out_hash) {
        weights::XxHash64 hasher;
        std::size_t off = 0;
        const std::size_t len = buf.size();
        while (off < len) {
            if (throttled_async) {
                std::unique_lock<std::mutex> alk(async_mu);
                while (check_busy() && !stopping) {
                    {
                        std::lock_guard<std::mutex> mlk(mu);
                        stats.async_pauses += 1;
                    }
                    async_cv.wait_for(alk, std::chrono::milliseconds(5));
                }
                if (stopping) {
                    return false;
                }
            }
            const std::size_t take = (max_chunk > 0)
                ? std::min(max_chunk, len - off)
                : (len - off);
            hasher.update(buf.data() + off, take);
            if (!pwrite_exact(fd, buf.data() + off, take, file_offset + off)) {
                return false;
            }
            off += take;
        }
        out_hash = hasher.digest();
        return true;
    }

    // Writes a prepared segment to disk (in .tmp -> fsync -> rename) without
    // holding `mu` during the heavy I/O.
    struct WriteJobResult {
        bool ok = false;
        PrefixStoreSegmentMeta meta;
    };

    WriteJobResult write_segment_file(
        std::uint64_t segment_id,
        const PrefixStoreScope& scope,
        std::span<const std::int32_t> tokens,
        std::span<const std::uint32_t> physical_page_ids,
        const KvPoolView* kv_pool,
        const OwnedPrefixPayload* owned_payload,
        const PrefixCheckpointData* checkpoint,
        bool throttled_async) {
        const std::uint32_t num_pages = static_cast<std::uint32_t>(physical_page_ids.size());
        const std::uint32_t num_kv_slices = scope.num_kv_layers * 2u;
        const std::uint32_t num_cp_slices =
            (checkpoint != nullptr) ? static_cast<std::uint32_t>(checkpoint->layer_blobs.size()) : 0u;

        const std::uint64_t header_bytes =
            sizeof(SegmentHeader) +
            static_cast<std::uint64_t>(num_kv_slices + num_cp_slices) * sizeof(SliceDesc) +
            tokens.size() * sizeof(std::int32_t);
        const std::uint64_t data_region_offset = align_up(header_bytes, kPrefixStoreAlignment);

        std::vector<SliceDesc> kv_slices(num_kv_slices);
        std::vector<SliceDesc> cp_slices(num_cp_slices);

        std::uint64_t cur_off = data_region_offset;
        const std::uint64_t kv_slice_bytes =
            static_cast<std::uint64_t>(num_pages) * scope.kv_page_bytes_per_layer;
        const std::uint64_t kv_slice_aligned = align_up(kv_slice_bytes, kPrefixStoreAlignment);

        for (std::uint32_t s = 0; s < num_kv_slices; ++s) {
            kv_slices[s].file_offset = cur_off;
            kv_slices[s].byte_size = kv_slice_bytes;
            kv_slices[s].aligned_size = kv_slice_aligned;
            kv_slices[s].payload_xxhash64 = 0;
            cur_off += kv_slice_aligned;
        }
        for (std::uint32_t c = 0; c < num_cp_slices; ++c) {
            const std::uint64_t bsize = checkpoint->layer_blobs[c].size();
            const std::uint64_t baligned = align_up(bsize, kPrefixStoreAlignment);
            cp_slices[c].file_offset = cur_off;
            cp_slices[c].byte_size = bsize;
            cp_slices[c].aligned_size = baligned;
            cp_slices[c].payload_xxhash64 = 0;
            cur_off += baligned;
        }
        const std::uint64_t total_file_size = align_up(cur_off, kPrefixStoreAlignment);

        const auto final_path = seg_path(segment_id);
        const auto tmp_path = std::filesystem::path(final_path.string() + ".tmp");

        ScopedFd fd(::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644));
        if (fd.fd < 0) {
            return {};
        }
        set_nocache(fd.fd, cfg.use_nocache_io);

        // Pre-extend file to exact 16 KiB-aligned size (zero-filled tail padding).
        if (::ftruncate(fd.fd, static_cast<off_t>(total_file_size)) != 0) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return {};
        }

        const auto page_runs = coalesce_page_runs(physical_page_ids);
        const std::uint32_t total_slices = num_kv_slices + num_cp_slices;
        const std::size_t max_chunk = throttled_async ? cfg.async_write_chunk_bytes : 0;

        auto write_slice_range = [&](std::uint32_t idx) -> bool {
            if (idx < num_kv_slices) {
                const std::uint32_t layer_idx = idx / 2u;
                const bool is_v = (idx % 2u) != 0;
                const auto& desc = kv_slices[idx];
                weights::XxHash64 hasher;

                if (kv_pool != nullptr) {
                    const auto* base = static_cast<const std::uint8_t*>(
                        is_v ? kv_pool->v_pools[layer_idx] : kv_pool->k_pools[layer_idx]);
                    std::uint64_t foff = desc.file_offset;
                    for (const auto& run : page_runs) {
                        const std::uint64_t src_off =
                            static_cast<std::uint64_t>(run.first_pid) * scope.kv_page_bytes_per_layer;
                        const std::size_t run_bytes =
                            static_cast<std::size_t>(run.count) * scope.kv_page_bytes_per_layer;
                        hasher.update(base + src_off, run_bytes);
                        if (!pwrite_exact(fd.fd, base + src_off, run_bytes, foff)) {
                            return false;
                        }
                        foff += run_bytes;
                    }
                } else if (owned_payload != nullptr) {
                    const auto& buf = is_v
                        ? owned_payload->v_pages[layer_idx]
                        : owned_payload->k_pages[layer_idx];
                    if (!write_throttled_blob(fd.fd, buf, desc.file_offset, max_chunk,
                                              throttled_async, kv_slices[idx].payload_xxhash64)) {
                        return false;
                    }
                    return true;
                }
                kv_slices[idx].payload_xxhash64 = hasher.digest();
            } else {
                const std::uint32_t c = idx - num_kv_slices;
                if (!write_throttled_blob(fd.fd, checkpoint->layer_blobs[c],
                                          cp_slices[c].file_offset, max_chunk,
                                          throttled_async, cp_slices[c].payload_xxhash64)) {
                    return false;
                }
            }
            return true;
        };

        const bool io_ok = run_parallel_slices(
            total_slices, throttled_async ? 1u : cfg.io_threads, write_slice_range);

        if (!io_ok) {
            ::close(fd.fd);
            fd.fd = -1;
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return {};
        }

        const auto chain = PrefixStore::compute_token_hash_chain(tokens);
        const std::uint64_t chain_hash = chain.empty() ? 0ULL : chain.back();

        SegmentHeader hdr{};
        std::memcpy(hdr.magic, kSegmentMagic, 4);
        hdr.format_version = kPrefixStoreFormatVersion;
        hdr.model_fingerprint = scope.model_file_fingerprint;
        hdr.cache_format_version = scope.cache_format_version;
        hdr.kv_quant = static_cast<std::uint32_t>(scope.kv_quant);
        hdr.page_tokens = scope.page_tokens;
        hdr.num_kv_layers = scope.num_kv_layers;
        hdr.num_opaque_layers = scope.num_opaque_layers;
        hdr.token_count = static_cast<std::uint32_t>(tokens.size());
        hdr.num_pages = num_pages;
        hdr.has_checkpoint = (checkpoint != nullptr) ? 1u : 0u;
        hdr.checkpoint_kind = checkpoint ? static_cast<std::uint32_t>(checkpoint->kind) : 0u;
        hdr.checkpoint_token_pos = checkpoint ? checkpoint->token_pos : 0u;
        hdr.kv_page_bytes_per_layer = scope.kv_page_bytes_per_layer;
        hdr.token_hash_chain = chain_hash;
        hdr.branch_id = checkpoint ? checkpoint->branch_id : 0ULL;
        hdr.cp_accounted_bytes = checkpoint ? checkpoint->accounted_bytes : 0ULL;
        hdr.data_region_offset = data_region_offset;
        hdr.total_file_size = total_file_size;
        hdr.header_xxhash64 = 0;

        std::vector<std::uint8_t> hdr_buf(data_region_offset, 0);
        std::size_t pos = sizeof(SegmentHeader);
        if (!kv_slices.empty()) {
            std::memcpy(hdr_buf.data() + pos, kv_slices.data(), kv_slices.size() * sizeof(SliceDesc));
            pos += kv_slices.size() * sizeof(SliceDesc);
        }
        if (!cp_slices.empty()) {
            std::memcpy(hdr_buf.data() + pos, cp_slices.data(), cp_slices.size() * sizeof(SliceDesc));
            pos += cp_slices.size() * sizeof(SliceDesc);
        }
        if (!tokens.empty()) {
            std::memcpy(hdr_buf.data() + pos, tokens.data(), tokens.size() * sizeof(std::int32_t));
        }

        weights::XxHash64 hdr_hasher;
        hdr_hasher.update(&hdr, sizeof(hdr));
        hdr_hasher.update(hdr_buf.data() + sizeof(SegmentHeader),
                          header_bytes - sizeof(SegmentHeader));
        hdr.header_xxhash64 = hdr_hasher.digest();
        std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));

        if (!pwrite_exact(fd.fd, hdr_buf.data(), hdr_buf.size(), 0)) {
            ::close(fd.fd);
            fd.fd = -1;
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return {};
        }

        ::fsync(fd.fd);
        ::close(fd.fd);
        fd.fd = -1;

        std::filesystem::rename(tmp_path, final_path);
        fsync_dir_best_effort(cfg.store_dir);

        WriteJobResult res;
        res.ok = true;
        res.meta.segment_id = segment_id;
        res.meta.scope = scope;
        res.meta.token_count = static_cast<std::uint32_t>(tokens.size());
        res.meta.num_pages = num_pages;
        res.meta.token_hash_chain = chain_hash;
        res.meta.has_checkpoint = (checkpoint != nullptr);
        res.meta.checkpoint_kind = checkpoint ? checkpoint->kind : CheckpointKind::TurnTip;
        res.meta.branch_id = checkpoint ? checkpoint->branch_id : 0ULL;
        res.meta.total_file_size = total_file_size;
        return res;
    }

    void async_worker_loop() {
        while (true) {
            OwnedPrefixPayload job;
            {
                std::unique_lock<std::mutex> lk(async_mu);
                async_cv.wait(lk, [&]() {
                    return stopping || (!async_queue.empty() && !check_busy());
                });
                if (stopping) {
                    return;
                }
                if (async_queue.empty()) {
                    continue;
                }
                if (check_busy()) {
                    {
                        std::lock_guard<std::mutex> mlk(mu);
                        stats.async_pauses += 1;
                    }
                    async_cv.wait_for(lk, std::chrono::milliseconds(5));
                    continue;
                }
                job = std::move(async_queue.front());
                async_queue.pop_front();
                const std::uint64_t job_bytes = Impl::payload_bytes(job);
                async_queue_bytes -= job_bytes;
                async_busy_bytes = job_bytes;
                async_busy = true;
            }

            std::uint64_t seg_id = 0;
            {
                std::lock_guard<std::mutex> mlk(mu);
                seg_id = next_segment_id++;
            }

            const std::uint32_t num_pages =
                (static_cast<std::uint32_t>(job.tokens.size()) + job.scope.page_tokens - 1u) /
                job.scope.page_tokens;
            std::vector<std::uint32_t> seq_pids(num_pages);
            for (std::uint32_t i = 0; i < num_pages; ++i) {
                seq_pids[i] = i;
            }

            const auto wr = write_segment_file(
                seg_id, job.scope, job.tokens, seq_pids,
                nullptr, &job,
                job.has_checkpoint ? &job.checkpoint : nullptr,
                /*throttled_async=*/true);

            if (wr.ok) {
                std::lock_guard<std::mutex> mlk(mu);
                auto meta = wr.meta;
                insert_and_persist_entry_locked(meta, /*is_sync=*/false);
            }

            {
                std::lock_guard<std::mutex> lk(async_mu);
                async_busy = false;
                async_busy_bytes = 0;
                if (async_queue.empty()) {
                    async_idle_cv.notify_all();
                }
            }
        }
    }
};

PrefixStore::PrefixStore(PrefixStoreConfig cfg)
    : cfg_(cfg)
    , impl_(std::make_unique<Impl>(std::move(cfg))) {
    cfg_ = impl_->cfg;
}

PrefixStore::~PrefixStore() = default;

std::filesystem::path PrefixStore::default_store_dir() {
    const char* home = std::getenv("HOME");
    std::filesystem::path base = (home && home[0] != '\0')
        ? std::filesystem::path(home)
        : std::filesystem::temp_directory_path();
    return base / "Library" / "Caches" / "m1infer" / "prefix-store";
}

std::uint64_t PrefixStore::compute_model_fingerprint(const std::filesystem::path& model_path) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(model_path, ec);
    if (ec) {
        return 0;
    }
    ScopedFd fd(::open(model_path.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        return 0;
    }

    weights::XxHash64 hasher;
    hasher.update(&fsize, sizeof(fsize));

    constexpr std::size_t kSample = 64ULL * 1024ULL;
    std::vector<std::uint8_t> buf(kSample);
    if (fsize <= 3ULL * kSample) {
        std::uint64_t off = 0;
        while (off < fsize) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(kSample, fsize - off));
            if (!pread_exact(fd.fd, buf.data(), take, off)) break;
            hasher.update(buf.data(), take);
            off += take;
        }
    } else {
        const std::uint64_t offsets[3] = {0, (fsize / 2) - (kSample / 2), fsize - kSample};
        for (std::uint64_t off : offsets) {
            if (pread_exact(fd.fd, buf.data(), kSample, off)) {
                hasher.update(buf.data(), kSample);
            }
        }
    }
    return hasher.digest();
}

std::vector<std::uint64_t> PrefixStore::compute_token_hash_chain(
    std::span<const std::int32_t> tokens) {
    std::vector<std::uint64_t> chain(tokens.size() + 1u);
    chain[0] = kHashChainSeed;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        chain[i + 1u] = weights::xxhash64(&tokens[i], sizeof(std::int32_t), chain[i]);
    }
    return chain;
}

std::filesystem::path PrefixStore::segment_path(std::uint64_t segment_id) const {
    return impl_->seg_path(segment_id);
}

std::filesystem::path PrefixStore::manifest_path() const {
    return impl_->man_path();
}

std::optional<PrefixStoreSegmentMeta> PrefixStore::flush_sync(
    const PrefixStoreScope& scope,
    std::span<const std::int32_t> tokens,
    std::span<const std::uint32_t> physical_page_ids,
    const KvPoolView& kv_pool,
    const PrefixCheckpointData* checkpoint,
    bool /*is_branch_tip*/) {
    if (tokens.size() < impl_->cfg.min_sync_flush_tokens) {
        return std::nullopt;
    }
    if (scope.num_kv_layers > 0 &&
        (kv_pool.k_pools.size() != scope.num_kv_layers ||
         kv_pool.v_pools.size() != scope.num_kv_layers)) {
        throw std::invalid_argument("PrefixStore::flush_sync: kv_pool layer count mismatch");
    }

    std::uint64_t seg_id = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        seg_id = impl_->next_segment_id++;
    }

    const auto wr = impl_->write_segment_file(
        seg_id, scope, tokens, physical_page_ids,
        &kv_pool, nullptr, checkpoint, /*throttled_async=*/false);
    if (!wr.ok) {
        return std::nullopt;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    auto meta = wr.meta;
    impl_->insert_and_persist_entry_locked(meta, /*is_sync=*/true);
    return meta;
}

bool PrefixStore::enqueue_async_write(OwnedPrefixPayload payload) {
    if (payload.tokens.size() < impl_->cfg.min_async_write_tokens) {
        return false;
    }
    const std::uint64_t bytes = Impl::payload_bytes(payload);
    const std::uint64_t cap = impl_->cfg.max_async_queue_bytes;
    std::uint64_t dropped = 0;
    bool rejected = false;
    {
        std::lock_guard<std::mutex> lk(impl_->async_mu);
        if (impl_->stopping) {
            return false;
        }
        // Never allocate more than the cap: drop the oldest queued payloads
        // (the newest checkpoint is the most useful for warm reuse) until the
        // new payload fits alongside the in-flight write. A payload that can
        // never fit is rejected without disturbing the queue.
        if (bytes > cap) {
            rejected = true;
        } else {
            while (!impl_->async_queue.empty() &&
                   impl_->async_queue_bytes + impl_->async_busy_bytes + bytes > cap) {
                impl_->async_queue_bytes -= Impl::payload_bytes(impl_->async_queue.front());
                impl_->async_queue.pop_front();
                ++dropped;
            }
            if (impl_->async_queue_bytes + impl_->async_busy_bytes + bytes > cap) {
                rejected = true;
            } else {
                impl_->async_queue.push_back(std::move(payload));
                impl_->async_queue_bytes += bytes;
            }
        }
    }
    if (dropped > 0 || rejected) {
        std::lock_guard<std::mutex> mlk(impl_->mu);
        impl_->stats.async_dropped += dropped;
        if (rejected) impl_->stats.async_rejected += 1;
    }
    if (rejected) {
        return false;
    }
    {
        std::lock_guard<std::mutex> mlk(impl_->mu);
        impl_->stats.async_enqueued += 1;
    }
    impl_->async_cv.notify_one();
    return true;
}

bool PrefixStore::async_write_fits(std::uint64_t bytes) const {
    std::lock_guard<std::mutex> lk(impl_->async_mu);
    return !impl_->stopping &&
           impl_->async_queue_bytes + impl_->async_busy_bytes + bytes <=
               impl_->cfg.max_async_queue_bytes;
}

void PrefixStore::drain_async_writes() {
    std::unique_lock<std::mutex> lk(impl_->async_mu);
    impl_->async_idle_cv.wait(lk, [&]() {
        return impl_->stopping || (impl_->async_queue.empty() && !impl_->async_busy);
    });
}

void PrefixStore::set_expert_streaming_busy(bool busy) {
    impl_->expert_streaming_busy.store(busy, std::memory_order_release);
    if (!busy) {
        impl_->async_cv.notify_all();
    }
}

void PrefixStore::set_expert_streaming_busy_hook(std::function<bool()> hook) {
    std::lock_guard<std::mutex> lk(impl_->hook_mu);
    impl_->expert_streaming_busy_hook = std::move(hook);
}

bool PrefixStore::is_expert_streaming_busy() const {
    return impl_->check_busy();
}

std::vector<PrefixStoreSegmentMeta> PrefixStore::find_best_matches(
    const PrefixStoreScope& scope,
    std::span<const std::int32_t> tokens) const {
    std::vector<PrefixStoreSegmentMeta> matches;
    if (tokens.empty()) {
        return matches;
    }
    const auto chain = compute_token_hash_chain(tokens);
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (const auto& e : impl_->entries) {
        if (e.scope == scope &&
            e.token_count > 0 &&
            e.token_count <= tokens.size() &&
            e.token_hash_chain == chain[e.token_count]) {
            matches.push_back(e);
        }
    }
    std::sort(matches.begin(), matches.end(),
              [](const PrefixStoreSegmentMeta& a, const PrefixStoreSegmentMeta& b) {
                  if (a.token_count != b.token_count) {
                      return a.token_count > b.token_count;
                  }
                  return a.last_access_seq > b.last_access_seq;
              });
    return matches;
}

std::optional<PrefixStoreSegmentMeta> PrefixStore::find_best_match(
    const PrefixStoreScope& scope,
    std::span<const std::int32_t> tokens) const {
    const auto matches = find_best_matches(scope, tokens);
    if (matches.empty()) {
        return std::nullopt;
    }
    return matches.front();
}

void PrefixStore::pin_segment(std::uint64_t segment_id) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pinned_segments[segment_id] += 1;
}

void PrefixStore::unpin_segment(std::uint64_t segment_id) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->pinned_segments.find(segment_id);
    if (it != impl_->pinned_segments.end()) {
        if (it->second <= 1) {
            impl_->pinned_segments.erase(it);
        } else {
            it->second -= 1;
        }
    }
}

PrefixStore::RestoreResult PrefixStore::restore_segment(
    std::uint64_t segment_id,
    std::span<const std::uint32_t> dst_physical_page_ids,
    const KvPoolView& dst_kv_pool,
    std::uint32_t skip_pages) {
    RestoreResult res;

    PrefixStoreSegmentMeta meta{};
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        auto it = std::find_if(impl_->entries.begin(), impl_->entries.end(),
                               [segment_id](const PrefixStoreSegmentMeta& m) {
                                   return m.segment_id == segment_id;
                               });
        if (it == impl_->entries.end()) {
            return res;
        }
        meta = *it;
        impl_->pinned_segments[segment_id] += 1;
    }

    struct PinGuard {
        PrefixStore* store;
        std::uint64_t id;
        ~PinGuard() { store->unpin_segment(id); }
    } pin_guard{this, segment_id};

    auto mark_corrupt = [&]() {
        std::lock_guard<std::mutex> lk(impl_->mu);
        std::error_code ec;
        std::filesystem::remove(impl_->seg_path(segment_id), ec);
        impl_->entries.erase(
            std::remove_if(impl_->entries.begin(), impl_->entries.end(),
                           [segment_id](const PrefixStoreSegmentMeta& m) {
                               return m.segment_id == segment_id;
                           }),
            impl_->entries.end());
        impl_->stats.corruptions_detected += 1;
        impl_->recompute_disk_totals_locked();
        impl_->persist_manifest_locked();
        res.ok = false;
        res.corrupted = true;
    };

    const auto sp = impl_->seg_path(segment_id);
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(sp, ec);
    if (ec || fsize < kPrefixStoreAlignment || fsize != meta.total_file_size) {
        mark_corrupt();
        return res;
    }

    ScopedFd fd(::open(sp.c_str(), O_RDONLY));
    if (fd.fd < 0) {
        mark_corrupt();
        return res;
    }
    set_nocache(fd.fd, impl_->cfg.use_nocache_io);

    SegmentHeader hdr{};
    if (!pread_exact(fd.fd, &hdr, sizeof(hdr), 0)) {
        mark_corrupt();
        return res;
    }
    if (std::memcmp(hdr.magic, kSegmentMagic, 4) != 0 ||
        hdr.format_version != kPrefixStoreFormatVersion ||
        hdr.model_fingerprint != meta.scope.model_file_fingerprint ||
        hdr.cache_format_version != meta.scope.cache_format_version ||
        hdr.kv_quant != static_cast<std::uint32_t>(meta.scope.kv_quant) ||
        hdr.num_kv_layers != meta.scope.num_kv_layers ||
        hdr.num_opaque_layers != meta.scope.num_opaque_layers ||
        hdr.token_count != meta.token_count ||
        hdr.num_pages != meta.num_pages ||
        hdr.data_region_offset < sizeof(SegmentHeader) ||
        hdr.data_region_offset > fsize ||
        hdr.total_file_size != fsize) {
        mark_corrupt();
        return res;
    }

    const std::uint32_t num_kv_slices = hdr.num_kv_layers * 2u;
    const std::uint32_t num_cp_slices = hdr.has_checkpoint ? hdr.num_opaque_layers : 0u;
    const std::uint64_t header_bytes =
        sizeof(SegmentHeader) +
        static_cast<std::uint64_t>(num_kv_slices + num_cp_slices) * sizeof(SliceDesc) +
        static_cast<std::uint64_t>(hdr.token_count) * sizeof(std::int32_t);
    if (header_bytes > hdr.data_region_offset) {
        mark_corrupt();
        return res;
    }

    std::vector<std::uint8_t> hdr_tail(header_bytes - sizeof(SegmentHeader));
    if (!hdr_tail.empty() && !pread_exact(fd.fd, hdr_tail.data(), hdr_tail.size(), sizeof(SegmentHeader))) {
        mark_corrupt();
        return res;
    }

    const std::uint64_t stored_hdr_hash = hdr.header_xxhash64;
    hdr.header_xxhash64 = 0;
    weights::XxHash64 hdr_hasher;
    hdr_hasher.update(&hdr, sizeof(hdr));
    if (!hdr_tail.empty()) {
        hdr_hasher.update(hdr_tail.data(), hdr_tail.size());
    }
    if (hdr_hasher.digest() != stored_hdr_hash) {
        mark_corrupt();
        return res;
    }

    std::vector<SliceDesc> kv_slices(num_kv_slices);
    std::vector<SliceDesc> cp_slices(num_cp_slices);
    res.tokens.resize(hdr.token_count);

    std::size_t off = 0;
    if (!kv_slices.empty()) {
        std::memcpy(kv_slices.data(), hdr_tail.data() + off, kv_slices.size() * sizeof(SliceDesc));
        off += kv_slices.size() * sizeof(SliceDesc);
    }
    if (!cp_slices.empty()) {
        std::memcpy(cp_slices.data(), hdr_tail.data() + off, cp_slices.size() * sizeof(SliceDesc));
        off += cp_slices.size() * sizeof(SliceDesc);
    }
    if (!res.tokens.empty()) {
        std::memcpy(res.tokens.data(), hdr_tail.data() + off, res.tokens.size() * sizeof(std::int32_t));
    }

    if (dst_physical_page_ids.size() < hdr.num_pages ||
        dst_kv_pool.k_pools.size() != hdr.num_kv_layers ||
        dst_kv_pool.v_pools.size() != hdr.num_kv_layers) {
        res.ok = false;
        res.corrupted = false;
        return res;
    }

    if (hdr.has_checkpoint) {
        PrefixCheckpointData cp;
        cp.kind = static_cast<CheckpointKind>(hdr.checkpoint_kind);
        cp.token_pos = hdr.checkpoint_token_pos;
        cp.branch_id = hdr.branch_id;
        cp.accounted_bytes = hdr.cp_accounted_bytes;
        cp.layer_blobs.resize(num_cp_slices);
        for (std::uint32_t c = 0; c < num_cp_slices; ++c) {
            if (cp_slices[c].file_offset % kPrefixStoreAlignment != 0 ||
                cp_slices[c].file_offset + cp_slices[c].byte_size > fsize) {
                mark_corrupt();
                return res;
            }
            cp.layer_blobs[c].resize(cp_slices[c].byte_size);
        }
        res.checkpoint = std::move(cp);
    }

    const auto dst_runs = coalesce_page_runs(dst_physical_page_ids.first(hdr.num_pages));
    const std::uint32_t total_slices = num_kv_slices + num_cp_slices;

    auto read_slice = [&](std::uint32_t idx) -> bool {
        if (idx < num_kv_slices) {
            const std::uint32_t layer_idx = idx / 2u;
            const bool is_v = (idx % 2u) != 0;
            const auto& desc = kv_slices[idx];
            if (desc.file_offset % kPrefixStoreAlignment != 0 ||
                desc.byte_size != static_cast<std::uint64_t>(hdr.num_pages) * hdr.kv_page_bytes_per_layer ||
                desc.file_offset + desc.byte_size > fsize) {
                return false;
            }
            auto* base = static_cast<std::uint8_t*>(
                is_v ? dst_kv_pool.v_pools[layer_idx] : dst_kv_pool.k_pools[layer_idx]);
            weights::XxHash64 hasher;
            std::uint64_t foff = desc.file_offset;
            constexpr std::size_t kL2ChunkBytes = 2ULL * 1024ULL * 1024ULL;
            if (skip_pages > 0) {
                // The first `skip_pages` logical pages are already resident and
                // correct in the destination pool; only read the missing tail.
                // Neither the resident prefix nor the tail is xxHash64-checked
                // here: the stored payload hash covers every page in order, so
                // it cannot be checked without re-reading the resident part
                // (which would defeat the skip). Header and slice descriptors
                // are still validated above; callers own the resident pages.
                const std::uint32_t first = std::min(skip_pages, hdr.num_pages);
                const std::size_t page_bytes =
                    static_cast<std::size_t>(hdr.kv_page_bytes_per_layer);
                for (std::uint32_t p = first; p < hdr.num_pages; ++p) {
                    auto* dst = base + static_cast<std::size_t>(dst_physical_page_ids[p]) * page_bytes;
                    if (!pread_exact(fd.fd, dst, page_bytes,
                                     desc.file_offset + static_cast<std::uint64_t>(p) * page_bytes)) {
                        return false;
                    }
                }
                return true;
            }
            for (const auto& run : dst_runs) {
                const std::uint64_t dst_off =
                    static_cast<std::uint64_t>(run.first_pid) * hdr.kv_page_bytes_per_layer;
                const std::size_t run_bytes =
                    static_cast<std::size_t>(run.count) * hdr.kv_page_bytes_per_layer;
                std::size_t done = 0;
                while (done < run_bytes) {
                    const std::size_t take = std::min(kL2ChunkBytes, run_bytes - done);
                    if (!pread_exact(fd.fd, base + dst_off + done, take, foff + done)) {
                        return false;
                    }
                    hasher.update(base + dst_off + done, take);
                    done += take;
                }
                foff += run_bytes;
            }
            return hasher.digest() == desc.payload_xxhash64;
        } else {
            const std::uint32_t c = idx - num_kv_slices;
            const auto& desc = cp_slices[c];
            auto& blob = res.checkpoint->layer_blobs[c];
            if (!blob.empty() && !pread_exact(fd.fd, blob.data(), blob.size(), desc.file_offset)) {
                return false;
            }
            const std::uint64_t h = weights::xxhash64(blob.data(), blob.size());
            return h == desc.payload_xxhash64;
        }
    };

    const bool io_ok = run_parallel_slices(total_slices, impl_->cfg.io_threads, read_slice);

    if (!io_ok) {
        mark_corrupt();
        return res;
    }

    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (auto& e : impl_->entries) {
            if (e.segment_id == segment_id) {
                e.last_access_seq = ++impl_->lru_clock;
                break;
            }
        }
        impl_->stats.restores += 1;
        impl_->manifest_dirty = true;
    }

    res.ok = true;
    res.corrupted = false;
    return res;
}

PrefixStoreStats PrefixStore::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

} // namespace m1infer::core
