#pragma once

// Positioned file reads shared by the weight loaders, the Prefix Store and the
// expert streamer. One implementation of the EINTR/short-read loop instead of
// a copy per translation unit.

#include <cerrno>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

namespace m1infer::weights {

// macOS pread() fails with EINVAL when nbyte > INT_MAX (2 GiB - 1).
inline constexpr std::uint64_t kMaxPreadChunkBytes =
    static_cast<std::uint64_t>(std::numeric_limits<int>::max());

// Reads exactly n_bytes starting at file_offset via `read_fn(buf, count, off)`.
// Chunks every request to at most `max_chunk` bytes, retries EINTR and short
// reads, and returns false on error or unexpected EOF (leaving errno intact).
template <typename ReadFn>
inline bool pread_exact_with(ReadFn&& read_fn,
                             void* dst,
                             std::uint64_t n_bytes,
                             std::uint64_t file_offset,
                             std::uint64_t max_chunk = kMaxPreadChunkBytes) {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::uint64_t done = 0;
    while (done < n_bytes) {
        const std::uint64_t remaining = n_bytes - done;
        const std::size_t req = static_cast<std::size_t>(
            remaining < max_chunk ? remaining : max_chunk);
        const ssize_t r = read_fn(out + done,
                                  req,
                                  static_cast<off_t>(file_offset + done));
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        done += static_cast<std::uint64_t>(r);
    }
    return true;
}

// Reads exactly n_bytes starting at file_offset. Returns false on error or
// unexpected EOF (errno is left describing the error). Chunks reads to
// INT_MAX bytes and retries EINTR and short reads.
inline bool pread_exact(int fd,
                        void* dst,
                        std::uint64_t n_bytes,
                        std::uint64_t file_offset) {
    return pread_exact_with(
        [fd](void* buf, std::size_t count, off_t offset) -> ssize_t {
            return ::pread(fd, buf, count, offset);
        },
        dst, n_bytes, file_offset);
}

// Same read, throwing std::runtime_error tagged with `context` on failure.
inline void pread_exact_or_throw(int fd,
                                 void* dst,
                                 std::uint64_t n_bytes,
                                 std::uint64_t file_offset,
                                 std::string_view context) {
    if (!pread_exact(fd, dst, n_bytes, file_offset)) {
        std::string msg(context);
        msg.append(": pread() failed");
        if (errno == 0) {
            msg.append(" (unexpected EOF)");
        }
        throw std::runtime_error(std::move(msg));
    }
}

} // namespace m1infer::weights
