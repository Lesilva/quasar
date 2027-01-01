// Quasar SM120 Multi-Threaded Parallel Safetensors Range Loader + Pinned Staging Allocator.
// Eliminates single-threaded safetensors mmap/copy bottlenecks on warm boot by coalescing
// contiguous tensor slices, splitting into 4 MiB stripes, and executing parallel pread()
// directly into CUDA pinned staging memory with the Python GIL released.
#include <torch/extension.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int64_t kRangeChunkBytes = 4LL << 20;  // 4 MiB parallel pread stripe
constexpr int64_t kDefaultReadThreads = 16;
constexpr int64_t kMaxReadThreads = 32;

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

struct ScopedFd {
    int fd_ = -1;

    explicit ScopedFd(int fd) : fd_(fd) {}
    ~ScopedFd() { close(); }

    void close() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    int get() const { return fd_; }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
};

struct ReadRange {
    int64_t file_off;
    int64_t dst_off;
    int64_t len;
};

}  // namespace

at::Tensor qf_alloc_pinned_u8(int64_t nbytes) {
    TORCH_CHECK(nbytes >= 0, "qf_alloc_pinned_u8: negative nbytes ", nbytes);

    const auto options = at::TensorOptions().dtype(at::kByte).device(at::kCPU);
    if (nbytes == 0) {
        return at::empty({0}, options);
    }

    TORCH_CHECK(
        static_cast<uint64_t>(nbytes) <= std::numeric_limits<size_t>::max(),
        "qf_alloc_pinned_u8: nbytes overflow ",
        nbytes);

    void* cuda_host_ptr = nullptr;
    {
        ScopedGilReleaseIfHeld gil_release;
        cudaError_t err = cudaHostAlloc(
            &cuda_host_ptr,
            static_cast<size_t>(nbytes),
            cudaHostAllocDefault);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            cuda_host_ptr = nullptr;
        }
    }

    if (cuda_host_ptr != nullptr) {
        auto deleter = [](void* p) {
            if (p != nullptr) {
                cudaError_t ferr = cudaFreeHost(p);
                if (ferr != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        };
        return at::from_blob(cuda_host_ptr, {nbytes}, deleter, options);
    }

    // Clean fallback when CUDA host allocation is unavailable (e.g. CPU-only host).
    try {
        return at::empty({nbytes}, options.pinned_memory(true));
    } catch (...) {
        return at::empty({nbytes}, options);
    }
}

int64_t qf_pread_ranges_parallel(
    const std::string& path,
    const at::Tensor& dst_u8,
    const std::vector<int64_t>& file_offsets,
    const std::vector<int64_t>& dst_offsets,
    const std::vector<int64_t>& lengths,
    int64_t num_threads) {
    TORCH_CHECK(
        dst_u8.device().is_cpu(),
        "qf_pread_ranges_parallel: dst_u8 must be a CPU tensor");
    TORCH_CHECK(
        dst_u8.is_contiguous(),
        "qf_pread_ranges_parallel: dst_u8 must be contiguous");
    TORCH_CHECK(
        dst_u8.scalar_type() == at::kByte,
        "qf_pread_ranges_parallel: dst_u8 must have dtype uint8");

    const size_t n_ranges = file_offsets.size();
    TORCH_CHECK(
        dst_offsets.size() == n_ranges && lengths.size() == n_ranges,
        "qf_pread_ranges_parallel: file_offsets/dst_offsets/lengths size mismatch (",
        file_offsets.size(),
        ", ",
        dst_offsets.size(),
        ", ",
        lengths.size(),
        ")");

    if (n_ranges == 0) {
        return 0;
    }

    const int64_t dst_cap = static_cast<int64_t>(dst_u8.numel());
    const int64_t threads = std::max<int64_t>(
        1,
        std::min<int64_t>(
            kMaxReadThreads,
            num_threads > 0 ? num_threads : kDefaultReadThreads));

    ScopedFd fd(::open(path.c_str(), O_RDONLY));
    TORCH_CHECK(
        fd.get() >= 0,
        "qf_pread_ranges_parallel: failed to open '",
        path,
        "': ",
        std::strerror(errno));

    struct stat st {};
    if (::fstat(fd.get(), &st) != 0) {
        const int err = errno;
        TORCH_CHECK(
            false,
            "qf_pread_ranges_parallel: fstat failed for '",
            path,
            "': ",
            std::strerror(err));
    }
    const int64_t file_size = static_cast<int64_t>(st.st_size);

    std::vector<ReadRange> ranges;
    ranges.reserve(n_ranges);
    int64_t expected_bytes = 0;
    bool sorted_by_file_off = true;
    int64_t prev_file_off = -1;

    for (size_t i = 0; i < n_ranges; ++i) {
        const int64_t foff = file_offsets[i];
        const int64_t doff = dst_offsets[i];
        const int64_t len = lengths[i];
        TORCH_CHECK(
            len >= 0,
            "qf_pread_ranges_parallel: negative length at index ",
            i,
            ": ",
            len);
        if (len == 0) {
            continue;
        }
        TORCH_CHECK(
            foff >= 0 && foff <= file_size && len <= file_size - foff,
            "qf_pread_ranges_parallel: file range [",
            foff,
            ", ",
            foff + len,
            ") out of bounds for '",
            path,
            "' (size=",
            file_size,
            ")");
        TORCH_CHECK(
            doff >= 0 && doff <= dst_cap && len <= dst_cap - doff,
            "qf_pread_ranges_parallel: dst range [",
            doff,
            ", ",
            doff + len,
            ") out of bounds for dst_u8 (numel=",
            dst_cap,
            ")");
        if (foff < prev_file_off) {
            sorted_by_file_off = false;
        }
        prev_file_off = foff;
        ranges.push_back(ReadRange{foff, doff, len});
        expected_bytes += len;
    }

    if (expected_bytes == 0) {
        return 0;
    }

    if (!sorted_by_file_off) {
        std::sort(
            ranges.begin(),
            ranges.end(),
            [](const ReadRange& a, const ReadRange& b) {
                return a.file_off < b.file_off;
            });
    }

    // Coalesce adjacent contiguous ranges into large sequential extents.
    std::vector<ReadRange> coalesced;
    coalesced.reserve(ranges.size());
    for (const ReadRange& r : ranges) {
        if (!coalesced.empty()) {
            ReadRange& back = coalesced.back();
            if (back.file_off + back.len == r.file_off &&
                back.dst_off + back.len == r.dst_off) {
                back.len += r.len;
                continue;
            }
        }
        coalesced.push_back(r);
    }

    // Split large coalesced ranges into 4 MiB chunks for balanced parallel I/O.
    std::vector<ReadRange> tasks;
    tasks.reserve(coalesced.size() + static_cast<size_t>(expected_bytes / kRangeChunkBytes) + 1);
    for (const ReadRange& r : coalesced) {
        int64_t pos = 0;
        while (pos < r.len) {
            const int64_t chunk = std::min<int64_t>(kRangeChunkBytes, r.len - pos);
            tasks.push_back(ReadRange{r.file_off + pos, r.dst_off + pos, chunk});
            pos += chunk;
        }
    }

    uint8_t* dst_ptr = dst_u8.data_ptr<uint8_t>();
    const size_t num_tasks = tasks.size();
    const size_t num_workers = std::min<size_t>(
        static_cast<size_t>(threads),
        std::max<size_t>(size_t{1}, num_tasks));

    std::atomic<size_t> next_task{0};
    std::atomic<int64_t> bytes_read{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err_msg;

    const int raw_fd = fd.get();
    auto worker_fn = [&]() {
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_tasks) {
                break;
            }
            const ReadRange& task = tasks[idx];
            int64_t done = 0;
            while (done < task.len) {
                const ssize_t n = ::pread(
                    raw_fd,
                    dst_ptr + task.dst_off + done,
                    static_cast<size_t>(task.len - done),
                    static_cast<off_t>(task.file_off + done));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    const int err = errno;
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("pread failed at offset ") +
                                  std::to_string(task.file_off + done) + ": " +
                                  std::strerror(err);
                    }
                    return;
                }
                if (n == 0) {
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("unexpected EOF in pread at offset ") +
                                  std::to_string(task.file_off + done);
                    }
                    return;
                }
                done += static_cast<int64_t>(n);
                bytes_read.fetch_add(static_cast<int64_t>(n), std::memory_order_relaxed);
            }
        }
    };

    {
        ScopedGilReleaseIfHeld gil_release;
#ifdef POSIX_FADV_SEQUENTIAL
        (void)::posix_fadvise(raw_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
#ifdef POSIX_FADV_WILLNEED
        (void)::posix_fadvise(raw_fd, 0, 0, POSIX_FADV_WILLNEED);
#endif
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
        fd.close();
    }

    TORCH_CHECK(
        !failed.load(std::memory_order_relaxed),
        "qf_pread_ranges_parallel('",
        path,
        "'): ",
        err_msg);
    const int64_t total_read = bytes_read.load(std::memory_order_relaxed);
    TORCH_CHECK(
        total_read == expected_bytes,
        "qf_pread_ranges_parallel('",
        path,
        "'): short read (",
        total_read,
        " != ",
        expected_bytes,
        ")");
    return total_read;
}
