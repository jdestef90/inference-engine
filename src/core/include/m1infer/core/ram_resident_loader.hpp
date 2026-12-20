#pragma once

#include <m1infer/core/memory_ledger.hpp>
#include <m1infer/metal/zero_copy_buffer.hpp>
#include <m1infer/weights/weight_pack.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m1infer::core {

// Default RAM-Resident engine/activation scratch budget (~512 MiB, ADR-0006).
inline constexpr std::uint64_t kDefaultRamResidentScratchBytes = 512ULL * 1024 * 1024;

// Tensor alignment inside the RAM-Resident ZeroCopyBuffer pool.
inline constexpr std::uint64_t kTensorPoolAlignment = 32;

struct RamResidentBudget {
    std::uint64_t ceiling_bytes = 0;
    std::uint64_t weights_bytes = 0;             // Page-aligned pinned weights
    std::uint64_t scratch_bytes = 0;             // Page-aligned activation scratch
    std::uint64_t prefix_state_budget_bytes = 0; // 100% of remaining budget
};

// Computes the fixed load-time RAM-Resident Memory Ledger partition (ADR-0006):
// pinned weights + scratch, with 100% of remaining budget available for lazy
// Prefix State. Throws std::bad_alloc if weights + scratch exceed available
// ledger capacity.
RamResidentBudget compute_ram_resident_budget(
    const MemoryLedger& ledger,
    std::uint64_t weights_bytes,
    std::uint64_t scratch_bytes = kDefaultRamResidentScratchBytes);

struct LoadedTensorView {
    weights::TensorDescriptor descriptor;
    std::uint64_t buffer_offset = 0;
    void* data = nullptr;
};

// Owns a RAM-Resident model's 16 KiB-aligned ZeroCopyBuffer (vm_allocate +
// MTLBuffer) loaded via F_NOCACHE pread(), along with its MemoryLedger
// reservations. Releases 100% of resident bytes cleanly on unload() or
// destruction.
class RamResidentModelPool {
public:
    RamResidentModelPool() = default;
    ~RamResidentModelPool();

    RamResidentModelPool(const RamResidentModelPool&) = delete;
    RamResidentModelPool& operator=(const RamResidentModelPool&) = delete;
    RamResidentModelPool(RamResidentModelPool&& other) noexcept;
    RamResidentModelPool& operator=(RamResidentModelPool&& other) noexcept;

    static RamResidentModelPool load(
        const weights::GgufFile& gguf,
        MemoryLedger& ledger,
        std::uint64_t scratch_bytes = kDefaultRamResidentScratchBytes);

    // Weight Pack overload: loads the pinned dense tensors from a .m1pack or
    // from the transparent raw (split) GGUF fallback.
    static RamResidentModelPool load(
        const weights::WeightPack& pack,
        MemoryLedger& ledger,
        std::uint64_t scratch_bytes = kDefaultRamResidentScratchBytes);

    void unload() noexcept;

    bool is_loaded() const { return is_loaded_; }
    const RamResidentBudget& budget() const { return budget_; }
    const metal::ZeroCopyBuffer& buffer() const { return buffer_; }
    std::uint64_t resident_bytes() const {
        return is_loaded_ ? (budget_.weights_bytes + budget_.scratch_bytes) : 0;
    }

    const std::vector<LoadedTensorView>& tensors() const { return tensors_; }
    const LoadedTensorView* find_tensor(std::string_view name) const;

private:
    MemoryLedger* ledger_ = nullptr;
    RamResidentBudget budget_{};
    metal::ZeroCopyBuffer buffer_;
    std::vector<LoadedTensorView> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
    bool is_loaded_ = false;
};

} // namespace m1infer::core
