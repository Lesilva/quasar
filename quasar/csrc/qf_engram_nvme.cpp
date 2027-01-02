// SPDX-License-Identifier: Apache-2.0
// Quasar: Zero-Copy Multi-Threaded O_DIRECT Engram / PLE Row-Gathering Reader.
//
// Eliminates Python GIL contention, per-extent mmap() churn, and intermediate
// bytearray copies when streaming cold Engram / PLE rows directly from NVMe into
// CUDA host-pinned memory (`out_u8: [N, row_bytes] uint8`).
//
// Pipeline:
//   1. Validate fd, row_indices, row_bytes, base_offset, and out_u8 bounds.
//   2. Release the Python GIL (`ScopedGilReleaseIfHeld`).
//   3. Sort requested rows by file offset (deduplicating identical rows into the
//      same extent) and coalesce adjacent rows within `merge_gap_bytes` into
//      4 KiB-aligned extents (capped at max(4 MiB, aligned_row_bytes) for load
//      balancing and bounded bounce memory).
//   4. Check out reusable 4 KiB-aligned `posix_memalign` bounce buffers from a
//      process-wide pool (zero per-extent mmap, zero steady-state allocations).
//   5. Execute parallel `pread()` across `num_threads` (clamped 1..32), handling
//      both O_DIRECT and buffered fds transparently (including unaligned EOF
//      tails and EINVAL aligned-retry fallback).
//   6. Scatter each row directly into `out_u8[out_idx, :]` with zero extra copies.

#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int64_t kDirectAlignBytes = 4096;
constexpr int64_t kDefaultReadThreads = 8;
constexpr int64_t kMaxReadThreads = 32;
constexpr int64_t kMaxExtentBytes = 4LL << 20;     // 4 MiB per parallel extent
constexpr size_t kPoolMaxRetainedBytes = 8ULL << 20;  // Don't retain >8 MiB bounce bufs

struct ScopedGilReleaseIfHeld {
    PyThreadState* state_ = nullptr;

    ScopedGilReleaseIfHeld() {
        if (Py_IsInitialized() && PyGILState_Check()) {
            state_ = PyEval_SaveThread();
        }
    }

    ~ScopedGilReleaseIfHeld() {
        if (state_ != nullptr) {
            PyEval_RestoreThread(state_);
        }
    }

    ScopedGilReleaseIfHeld(const ScopedGilReleaseIfHeld&) = delete;
    ScopedGilReleaseIfHeld& operator=(const ScopedGilReleaseIfHeld&) = delete;
};

struct AlignedBounceBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    AlignedBounceBuf() = default;
    ~AlignedBounceBuf() { reset(); }

    AlignedBounceBuf(AlignedBounceBuf&& other) noexcept
        : ptr(other.ptr), cap(other.cap) {
        other.ptr = nullptr;
        other.cap = 0;
    }

    AlignedBounceBuf& operator=(AlignedBounceBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            cap = other.cap;
            other.ptr = nullptr;
            other.cap = 0;
        }
        return *this;
    }

    AlignedBounceBuf(const AlignedBounceBuf&) = delete;
    AlignedBounceBuf& operator=(const AlignedBounceBuf&) = delete;

    void reset() noexcept {
        if (ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensure(size_t required_bytes) {
        if (required_bytes == 0) {
            return true;
        }
        const size_t aligned_req =
            ((required_bytes + static_cast<size_t>(kDirectAlignBytes) - 1) /
             static_cast<size_t>(kDirectAlignBytes)) *
            static_cast<size_t>(kDirectAlignBytes);
        if (cap >= aligned_req && ptr != nullptr) {
            return true;
        }
        void* mem = nullptr;
        if (::posix_memalign(&mem, static_cast<size_t>(kDirectAlignBytes), aligned_req) != 0 ||
            mem == nullptr) {
            return false;
        }
        reset();
        ptr = static_cast<uint8_t*>(mem);
        cap = aligned_req;
        return true;
    }
};

class BounceBufferPool {
public:
    static BounceBufferPool& instance() {
        static BounceBufferPool pool;
        return pool;
    }

    AlignedBounceBuf acquire() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!free_list_.empty()) {
            AlignedBounceBuf buf = std::move(free_list_.back());
            free_list_.pop_back();
            return buf;
        }
        return AlignedBounceBuf{};
    }

    void release(AlignedBounceBuf&& buf) {
        if (buf.ptr == nullptr || buf.cap > kPoolMaxRetainedBytes) {
            buf.reset();
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (free_list_.size() < static_cast<size_t>(kMaxReadThreads)) {
            free_list_.push_back(std::move(buf));
        } else {
            buf.reset();
        }
    }

private:
    std::mutex mu_;
    std::vector<AlignedBounceBuf> free_list_;
};

struct PooledBounceGuard {
    AlignedBounceBuf buf;

    PooledBounceGuard() : buf(BounceBufferPool::instance().acquire()) {}
    ~PooledBounceGuard() { BounceBufferPool::instance().release(std::move(buf)); }

    PooledBounceGuard(const PooledBounceGuard&) = delete;
    PooledBounceGuard& operator=(const PooledBounceGuard&) = delete;
};

struct RowReq {
    int64_t file_off;
    int64_t out_idx;
};

struct ReadExtent {
    int64_t raw_start;
    int64_t raw_end;
    int64_t read_off;
    int64_t read_len;
    size_t req_begin;
    size_t req_end;
};

inline int64_t align_down_4k(int64_t v) {
    return (v / kDirectAlignBytes) * kDirectAlignBytes;
}

inline int64_t align_up_4k(int64_t v) {
    return ((v + kDirectAlignBytes - 1) / kDirectAlignBytes) * kDirectAlignBytes;
}

// Execute pread() into `dst` covering [read_off, read_off + read_len), succeeding
// as soon as at least `needed_len` bytes are read (handles unaligned EOF tails
// under O_DIRECT where `read_len` is rounded up to a 4 KiB boundary).
// Returns bytes read (>= needed_len) on success, or -1 with `err_out` set on error.
int64_t pread_extent_into(
    int fd,
    uint8_t* dst,
    int64_t read_off,
    int64_t read_len,
    int64_t needed_len,
    int& err_out,
    bool& eof_short_out) {
    err_out = 0;
    eof_short_out = false;
    int64_t done = 0;
    while (done < read_len) {
        const ssize_t n = ::pread(
            fd,
            dst + done,
            static_cast<size_t>(read_len - done),
            static_cast<off_t>(read_off + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = errno;
            return -1;
        }
        if (n == 0) {
            if (done >= needed_len) {
                return done;
            }
            eof_short_out = true;
            return -1;
        }
        done += static_cast<int64_t>(n);
        if (done >= needed_len && done >= read_len) {
            break;
        }
    }
    return done;
}

}  // namespace

int64_t qf_pread_engram_direct_into_pinned(
    int fd,
    const at::Tensor& row_indices,
    int64_t row_bytes,
    int64_t base_offset,
    const at::Tensor& out_u8,
    bool use_direct,
    int64_t num_threads,
    int64_t merge_gap_bytes) {
    TORCH_CHECK(fd >= 0, "qf_pread_engram_direct_into_pinned: invalid fd ", fd);
    TORCH_CHECK(row_bytes > 0, "qf_pread_engram_direct_into_pinned: row_bytes must be > 0, got ", row_bytes);
    TORCH_CHECK(base_offset >= 0, "qf_pread_engram_direct_into_pinned: base_offset must be >= 0, got ", base_offset);
    TORCH_CHECK(
        row_indices.device().is_cpu(),
        "qf_pread_engram_direct_into_pinned: row_indices must be a CPU tensor");
    TORCH_CHECK(
        row_indices.scalar_type() == at::kLong || row_indices.scalar_type() == at::kInt,
        "qf_pread_engram_direct_into_pinned: row_indices must be int64 or int32");
    TORCH_CHECK(
        out_u8.device().is_cpu(),
        "qf_pread_engram_direct_into_pinned: out_u8 must be a CPU tensor");
    TORCH_CHECK(
        out_u8.is_contiguous(),
        "qf_pread_engram_direct_into_pinned: out_u8 must be contiguous");
    TORCH_CHECK(
        out_u8.scalar_type() == at::kByte,
        "qf_pread_engram_direct_into_pinned: out_u8 must have dtype uint8");

    const at::Tensor idx_contig = row_indices.contiguous();
    const int64_t num_rows_req = static_cast<int64_t>(idx_contig.numel());
    if (num_rows_req == 0) {
        return 0;
    }

    TORCH_CHECK(
        row_bytes <= std::numeric_limits<int64_t>::max() / num_rows_req,
        "qf_pread_engram_direct_into_pinned: output size overflow");
    const int64_t required_out_bytes = num_rows_req * row_bytes;
    if (out_u8.dim() == 2) {
        TORCH_CHECK(
            out_u8.size(0) == num_rows_req && out_u8.size(1) == row_bytes,
            "qf_pread_engram_direct_into_pinned: out_u8 shape [",
            out_u8.size(0),
            ", ",
            out_u8.size(1),
            "] does not match [",
            num_rows_req,
            ", ",
            row_bytes,
            "]");
    } else {
        TORCH_CHECK(
            static_cast<int64_t>(out_u8.numel()) == required_out_bytes,
            "qf_pread_engram_direct_into_pinned: out_u8 numel ",
            out_u8.numel(),
            " != ",
            required_out_bytes);
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        TORCH_CHECK(
            false,
            "qf_pread_engram_direct_into_pinned: fstat(fd=",
            fd,
            ") failed: ",
            std::strerror(err));
    }
    const int64_t file_size = static_cast<int64_t>(st.st_size);
    TORCH_CHECK(
        base_offset <= file_size,
        "qf_pread_engram_direct_into_pinned: base_offset ",
        base_offset,
        " exceeds file size ",
        file_size);

    const int64_t max_valid_rows = (file_size - base_offset) / row_bytes;
    const int64_t threads = std::max<int64_t>(
        1,
        std::min<int64_t>(
            kMaxReadThreads,
            num_threads > 0 ? num_threads : kDefaultReadThreads));
    const int64_t gap = std::max<int64_t>(0, merge_gap_bytes);

    std::vector<RowReq> reqs(static_cast<size_t>(num_rows_req));
    if (idx_contig.scalar_type() == at::kLong) {
        const int64_t* idx_ptr = idx_contig.data_ptr<int64_t>();
        for (int64_t i = 0; i < num_rows_req; ++i) {
            const int64_t rid = idx_ptr[i];
            TORCH_CHECK(
                rid >= 0 && rid < max_valid_rows,
                "qf_pread_engram_direct_into_pinned: row_index ",
                rid,
                " out of bounds [0, ",
                max_valid_rows,
                ")");
            reqs[static_cast<size_t>(i)] = RowReq{base_offset + rid * row_bytes, i};
        }
    } else {
        const int32_t* idx_ptr = idx_contig.data_ptr<int32_t>();
        for (int64_t i = 0; i < num_rows_req; ++i) {
            const int64_t rid = static_cast<int64_t>(idx_ptr[i]);
            TORCH_CHECK(
                rid >= 0 && rid < max_valid_rows,
                "qf_pread_engram_direct_into_pinned: row_index ",
                rid,
                " out of bounds [0, ",
                max_valid_rows,
                ")");
            reqs[static_cast<size_t>(i)] = RowReq{base_offset + rid * row_bytes, i};
        }
    }

    uint8_t* const out_ptr = out_u8.data_ptr<uint8_t>();

    std::atomic<int64_t> total_bytes_read{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err_msg;

    {
        ScopedGilReleaseIfHeld gil_release;

        // Sort requested rows by file offset so duplicates are adjacent and
        // nearby rows coalesce into sequential 4 KiB-aligned NVMe extents.
        std::sort(
            reqs.begin(),
            reqs.end(),
            [](const RowReq& a, const RowReq& b) {
                if (a.file_off != b.file_off) {
                    return a.file_off < b.file_off;
                }
                return a.out_idx < b.out_idx;
            });

        const int64_t aligned_single_row = align_up_4k(row_bytes) + kDirectAlignBytes;
        const int64_t max_ext_span = std::max<int64_t>(kMaxExtentBytes, aligned_single_row);

        std::vector<ReadExtent> extents;
        extents.reserve(reqs.size());

        size_t cur_begin = 0;
        int64_t cur_start = reqs[0].file_off;
        int64_t cur_end = cur_start + row_bytes;
        int64_t cur_aligned_start = align_down_4k(cur_start);

        auto push_extent = [&](size_t begin_i, size_t end_i, int64_t raw_s, int64_t raw_e) {
            const int64_t read_off = use_direct ? align_down_4k(raw_s) : raw_s;
            const int64_t read_end = use_direct ? align_up_4k(raw_e) : raw_e;
            extents.push_back(ReadExtent{
                raw_s,
                raw_e,
                read_off,
                read_end - read_off,
                begin_i,
                end_i,
            });
        };

        for (size_t i = 1; i < reqs.size(); ++i) {
            const int64_t foff = reqs[i].file_off;
            const int64_t fend = foff + row_bytes;
            const bool within_gap = (foff <= cur_end + gap);
            const bool within_cap = (fend - cur_aligned_start <= max_ext_span);
            if (within_gap && within_cap) {
                if (fend > cur_end) {
                    cur_end = fend;
                }
            } else {
                push_extent(cur_begin, i, cur_start, cur_end);
                cur_begin = i;
                cur_start = foff;
                cur_end = fend;
                cur_aligned_start = align_down_4k(cur_start);
            }
        }
        push_extent(cur_begin, reqs.size(), cur_start, cur_end);

        const size_t num_extents = extents.size();
        const size_t num_workers = std::min<size_t>(
            static_cast<size_t>(threads),
            std::max<size_t>(size_t{1}, num_extents));
        std::atomic<size_t> next_ext{0};

        auto record_error = [&](const std::string& msg) {
            if (!failed.exchange(true, std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lk(err_mu);
                err_msg = msg;
            }
        };

        auto worker_fn = [&]() {
            PooledBounceGuard guard;
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t eidx = next_ext.fetch_add(1, std::memory_order_relaxed);
                if (eidx >= num_extents) {
                    break;
                }
                const ReadExtent& ext = extents[eidx];
                int64_t read_off = ext.read_off;
                int64_t read_len = ext.read_len;
                int64_t needed_len = ext.raw_end - read_off;

                if (!guard.buf.ensure(static_cast<size_t>(read_len))) {
                    record_error(
                        "posix_memalign failed for extent size " + std::to_string(read_len));
                    return;
                }

                int err = 0;
                bool eof_short = false;
                int64_t nread = pread_extent_into(
                    fd, guard.buf.ptr, read_off, read_len, needed_len, err, eof_short);

                // Graceful fallback: if caller passed an O_DIRECT fd with use_direct=false,
                // pread returns EINVAL on unaligned offset/length -> retry 4 KiB-aligned.
                if (nread < 0 && !use_direct && err == EINVAL) {
                    read_off = align_down_4k(ext.raw_start);
                    read_len = align_up_4k(ext.raw_end) - read_off;
                    needed_len = ext.raw_end - read_off;
                    if (!guard.buf.ensure(static_cast<size_t>(read_len))) {
                        record_error(
                            "posix_memalign failed on aligned retry for size " +
                            std::to_string(read_len));
                        return;
                    }
                    nread = pread_extent_into(
                        fd, guard.buf.ptr, read_off, read_len, needed_len, err, eof_short);
                }

                if (nread < 0) {
                    if (eof_short) {
                        record_error(
                            "unexpected EOF in pread at offset " + std::to_string(read_off) +
                            " (needed " + std::to_string(needed_len) + " bytes)");
                    } else {
                        record_error(
                            "pread failed at offset " + std::to_string(read_off) + ": " +
                            std::strerror(err));
                    }
                    return;
                }

                total_bytes_read.fetch_add(nread, std::memory_order_relaxed);

                // Scatter every row in this extent directly into pinned `out_u8`.
                const uint8_t* const src_base = guard.buf.ptr;
                for (size_t k = ext.req_begin; k < ext.req_end; ++k) {
                    const RowReq& req = reqs[k];
                    const int64_t rel_off = req.file_off - read_off;
                    std::memcpy(
                        out_ptr + req.out_idx * row_bytes,
                        src_base + rel_off,
                        static_cast<size_t>(row_bytes));
                }
            }
        };

        if (num_workers <= 1) {
            worker_fn();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(num_workers);
            for (size_t t = 0; t < num_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            for (auto& w : workers) {
                w.join();
            }
        }
    }

    TORCH_CHECK(
        !failed.load(std::memory_order_relaxed),
        "qf_pread_engram_direct_into_pinned(fd=",
        fd,
        "): ",
        err_msg);

    return total_bytes_read.load(std::memory_order_relaxed);
}
