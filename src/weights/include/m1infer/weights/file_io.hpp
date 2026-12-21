#pragma once

// Positioned file reads shared by the weight loaders, the Prefix Store and the
// expert streamer. One implementation of the EINTR/short-read loop instead of
// a copy per translation unit.

#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

namespace m1infer::weights {

// Reads exactly n_bytes starting at file_offset. Returns false on error or
// unexpected EOF (errno is left describing the error). Retries EINTR and
// short reads.
inline bool pread_exact(int fd,
                        void* dst,
                        std::uint64_t n_bytes,
                        std::uint64_t file_offset) {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::uint64_t done = 0;
    while (done < n_bytes) {
        const ssize_t r = ::pread(fd,
                                  out + done,
                                  static_cast<std::size_t>(n_bytes - done),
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
