// Quasar SM120 HugePage Pinned PLE Allocator + Multi-Threaded pread/pwrite Fast Loader.
// Eliminates 25-35 s 4 KiB page-fault/pin overhead and 50-60 s single-threaded safetensors
// copy on warm boot for large offloaded PLE embedding tables (e.g. 47.7 GiB Agent-Venus).
#include <torch/extension.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t kHugePageBytes = 2ULL << 20;  // 2 MiB x86_64 PMD hugepage
constexpr int64_t kIoChunkBytes = 64LL << 20;  // 64 MiB parallel I/O stripe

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

inline size_t round_up(size_t value, size_t align) {
    return ((value + align - 1) / align) * align;
}

bool thp_madvise_is_nonblocking() {
    if (const char* env = std::getenv("QUASAR_PLE_FORCE_THP")) {
        if (env[0] == '1' || env[0] == 'y' || env[0] == 'Y' || env[0] == 't' || env[0] == 'T') {
            return true;
        }
        if (env[0] == '0' || env[0] == 'n' || env[0] == 'N' || env[0] == 'f' || env[0] == 'F') {
            return false;
        }
    }
    // Linux default `defrag=[madvise]` triggers synchronous kernel memory compaction
    // on every 2 MiB fault under MADV_HUGEPAGE, causing multi-minute stalls when page
    // cache is warm (measured 5 s/GiB vs 0.10 s/GiB without MADV_HUGEPAGE!).
    // Only apply MADV_HUGEPAGE when THP defrag is explicitly non-blocking ([never]/[defer]).
    int fd = ::open("/sys/kernel/mm/transparent_hugepage/defrag", O_RDONLY);
    if (fd < 0) {
        return false;
    }
    char buf[256];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';
    return (std::strstr(buf, "[never]") != nullptr) || (std::strstr(buf, "[defer]") != nullptr);
}

void parallel_touch_pages(void* ptr, size_t total_bytes, size_t stride_bytes, size_t max_threads) {
    if (ptr == nullptr || total_bytes == 0 || stride_bytes == 0) {
        return;
    }
    const size_t num_pages = (total_bytes + stride_bytes - 1) / stride_bytes;
    const size_t num_workers = std::min<size_t>(
        std::max<size_t>(1, max_threads), std::max<size_t>(1, num_pages));
    auto* base = static_cast<volatile uint8_t*>(ptr);

    if (num_workers <= 1) {
        for (size_t p = 0; p < num_pages; ++p) {
            base[p * stride_bytes] = 0;
        }
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    for (size_t t = 0; t < num_workers; ++t) {
        workers.emplace_back([base, num_pages, num_workers, stride_bytes, t]() {
            const size_t start = (num_pages * t) / num_workers;
            const size_t end = (num_pages * (t + 1)) / num_workers;
            for (size_t p = start; p < end; ++p) {
                base[p * stride_bytes] = 0;
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
}

}  // namespace

at::Tensor qf_ple_alloc_hugepage_pinned(
    const std::vector<int64_t>& shape,
    at::ScalarType dtype) {
    int64_t numel = 1;
    for (int64_t d : shape) {
        TORCH_CHECK(d >= 0, "qf_ple_alloc_hugepage_pinned: negative dimension ", d);
        if (d == 0) {
            numel = 0;
        } else if (numel > 0) {
            TORCH_CHECK(
                numel <= std::numeric_limits<int64_t>::max() / d,
                "qf_ple_alloc_hugepage_pinned: shape element count overflow");
            numel *= d;
        }
    }

    const size_t elem_size = c10::elementSize(dtype);
    TORCH_CHECK(elem_size > 0, "qf_ple_alloc_hugepage_pinned: invalid dtype");

    const auto options = at::TensorOptions().dtype(dtype).device(at::kCPU);
    if (numel == 0) {
        return at::empty(shape, options);
    }

    TORCH_CHECK(
        static_cast<uint64_t>(numel) <= std::numeric_limits<size_t>::max() / elem_size,
        "qf_ple_alloc_hugepage_pinned: total byte size overflow");
    const size_t nbytes = static_cast<size_t>(numel) * elem_size;

    const long sys_page = ::sysconf(_SC_PAGESIZE);
    const size_t page_size = sys_page > 0 ? static_cast<size_t>(sys_page) : 4096ULL;
    const size_t align_bytes = std::max<size_t>(kHugePageBytes, page_size);
    TORCH_CHECK(
        nbytes <= std::numeric_limits<size_t>::max() - (2 * align_bytes),
        "qf_ple_alloc_hugepage_pinned: aligned allocation size overflow");
    const size_t alloc_bytes = round_up(nbytes, align_bytes);

    void* raw_ptr = MAP_FAILED;
    size_t raw_bytes = 0;
    void* aligned_ptr = nullptr;
    bool registered_mmap = false;
    void* cuda_host_ptr = nullptr;

    {
        ScopedGilReleaseIfHeld gil_release;

#ifdef MAP_HUGETLB
        // Prefer explicit hugepages if pre-reserved on host.
        raw_ptr = ::mmap(
            nullptr,
            alloc_bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB,
            -1,
            0);
        if (raw_ptr != MAP_FAILED) {
            raw_bytes = alloc_bytes;
            aligned_ptr = raw_ptr;
        }
#endif

        // Standard Linux path: anonymous mmap with 2 MiB alignment (+ MADV_HUGEPAGE only if non-blocking).
        bool use_thp_touch = false;
        if (raw_ptr == MAP_FAILED) {
            raw_bytes = alloc_bytes + align_bytes;
            raw_ptr = ::mmap(
                nullptr,
                raw_bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0);
            if (raw_ptr != MAP_FAILED) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(raw_ptr);
                const uintptr_t aligned_addr =
                    (addr + align_bytes - 1) & ~(static_cast<uintptr_t>(align_bytes) - 1);
                aligned_ptr = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
                if (thp_madvise_is_nonblocking()) {
                    (void)::madvise(aligned_ptr, alloc_bytes, MADV_HUGEPAGE);
                    use_thp_touch = true;
                }
#endif
            }
        }

        if (raw_ptr != MAP_FAILED && aligned_ptr != nullptr) {
            if (use_thp_touch) {
                // Pre-fault non-blocking 2 MiB THP pages in parallel before pinning.
                parallel_touch_pages(aligned_ptr, alloc_bytes, kHugePageBytes, 16);
            }

            // Use cudaHostRegisterDefault (flag 0): fast writable DMA-pinned registration
            // (~0.10 s/GiB = ~5 s for 47.7 GiB vs ~11 s cudaHostAlloc / >480 s sync THP defrag).
            cudaError_t err = cudaHostRegister(aligned_ptr, alloc_bytes, cudaHostRegisterDefault);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                err = cudaHostRegister(aligned_ptr, alloc_bytes, cudaHostRegisterMapped);
            }
            if (err == cudaSuccess) {
                registered_mmap = true;
            } else {
                (void)cudaGetLastError();
                (void)::munmap(raw_ptr, raw_bytes);
                raw_ptr = MAP_FAILED;
                aligned_ptr = nullptr;
            }
        }

        // Clean fallback #1: cudaHostAlloc when mmap/cudaHostRegister is unavailable.
        if (!registered_mmap) {
            cudaError_t herr = cudaHostAlloc(&cuda_host_ptr, nbytes, cudaHostAllocMapped);
            if (herr != cudaSuccess) {
                (void)cudaGetLastError();
                herr = cudaHostAlloc(&cuda_host_ptr, nbytes, cudaHostAllocDefault);
            }
            if (herr != cudaSuccess) {
                (void)cudaGetLastError();
                cuda_host_ptr = nullptr;
            }
        }
    }

    if (registered_mmap && aligned_ptr != nullptr) {
        auto deleter = [aligned_ptr, raw_ptr, raw_bytes](void*) {
            if (aligned_ptr != nullptr) {
                cudaError_t uerr = cudaHostUnregister(aligned_ptr);
                if (uerr != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            if (raw_ptr != nullptr && raw_ptr != MAP_FAILED) {
                (void)::munmap(raw_ptr, raw_bytes);
            }
        };
        return at::from_blob(aligned_ptr, shape, deleter, options);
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
        return at::from_blob(cuda_host_ptr, shape, deleter, options);
    }

    // Clean fallback #2: standard PyTorch pinned or CPU tensor (never crash).
    try {
        return at::empty(shape, options.pinned_memory(true));
    } catch (...) {
        return at::empty(shape, options);
    }
}

int64_t qf_ple_pread_parallel(
    const std::string& path,
    const at::Tensor& dst,
    int64_t num_threads) {
    TORCH_CHECK(dst.device().is_cpu(), "qf_ple_pread_parallel: dst must be a CPU tensor");
    TORCH_CHECK(dst.is_contiguous(), "qf_ple_pread_parallel: dst must be contiguous");

    const int64_t total_bytes =
        static_cast<int64_t>(dst.numel()) * static_cast<int64_t>(dst.element_size());
    const int64_t threads = std::max<int64_t>(1, std::min<int64_t>(64, num_threads > 0 ? num_threads : 24));

    int fd = ::open(path.c_str(), O_RDONLY);
    TORCH_CHECK(
        fd >= 0,
        "qf_ple_pread_parallel: failed to open '",
        path,
        "': ",
        std::strerror(errno));

    if (total_bytes == 0) {
        ::close(fd);
        return 0;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const int err = errno;
        ::close(fd);
        TORCH_CHECK(
            false,
            "qf_ple_pread_parallel: fstat failed for '",
            path,
            "': ",
            std::strerror(err));
    }
    if (static_cast<int64_t>(st.st_size) < total_bytes) {
        ::close(fd);
        TORCH_CHECK(
            false,
            "qf_ple_pread_parallel: file '",
            path,
            "' too small (",
            static_cast<int64_t>(st.st_size),
            " B < ",
            total_bytes,
            " B)");
    }

#ifdef POSIX_FADV_SEQUENTIAL
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_SEQUENTIAL);
#endif

    uint8_t* dst_ptr = static_cast<uint8_t*>(dst.data_ptr());
    const int64_t num_chunks = (total_bytes + kIoChunkBytes - 1) / kIoChunkBytes;
    const int64_t num_workers = std::min<int64_t>(threads, std::max<int64_t>(1, num_chunks));

    std::atomic<int64_t> next_chunk{0};
    std::atomic<int64_t> bytes_read{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err_msg;

    auto worker_fn = [&]() {
        while (!failed.load(std::memory_order_relaxed)) {
            const int64_t chunk_idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk_idx >= num_chunks) {
                break;
            }
            const int64_t offset = chunk_idx * kIoChunkBytes;
            const int64_t end = std::min<int64_t>(offset + kIoChunkBytes, total_bytes);
            int64_t cur = offset;
            while (cur < end) {
                const ssize_t n = ::pread(
                    fd,
                    dst_ptr + cur,
                    static_cast<size_t>(end - cur),
                    static_cast<off_t>(cur));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    const int err = errno;
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("pread failed at offset ") +
                                  std::to_string(cur) + ": " + std::strerror(err);
                    }
                    return;
                }
                if (n == 0) {
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("unexpected EOF in pread at offset ") +
                                  std::to_string(cur);
                    }
                    return;
                }
                cur += static_cast<int64_t>(n);
                bytes_read.fetch_add(static_cast<int64_t>(n), std::memory_order_relaxed);
            }
        }
    };

    {
        ScopedGilReleaseIfHeld gil_release;
        if (num_workers <= 1) {
            worker_fn();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(num_workers));
            for (int64_t t = 0; t < num_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            for (auto& w : workers) {
                w.join();
            }
        }
        ::close(fd);
    }

    TORCH_CHECK(
        !failed.load(std::memory_order_relaxed),
        "qf_ple_pread_parallel('",
        path,
        "'): ",
        err_msg);
    const int64_t total_read = bytes_read.load(std::memory_order_relaxed);
    TORCH_CHECK(
        total_read == total_bytes,
        "qf_ple_pread_parallel('",
        path,
        "'): short read (",
        total_read,
        " != ",
        total_bytes,
        ")");
    return total_read;
}

int64_t qf_ple_pwrite_parallel(
    const std::string& path,
    const at::Tensor& src,
    int64_t num_threads) {
    TORCH_CHECK(src.device().is_cpu(), "qf_ple_pwrite_parallel: src must be a CPU tensor");
    TORCH_CHECK(src.is_contiguous(), "qf_ple_pwrite_parallel: src must be contiguous");

    const int64_t total_bytes =
        static_cast<int64_t>(src.numel()) * static_cast<int64_t>(src.element_size());
    const int64_t threads = std::max<int64_t>(1, std::min<int64_t>(64, num_threads > 0 ? num_threads : 16));

    int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    TORCH_CHECK(
        fd >= 0,
        "qf_ple_pwrite_parallel: failed to open/create '",
        path,
        "': ",
        std::strerror(errno));

    if (::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
        const int err = errno;
        ::close(fd);
        TORCH_CHECK(
            false,
            "qf_ple_pwrite_parallel: ftruncate failed for '",
            path,
            "': ",
            std::strerror(err));
    }

    if (total_bytes == 0) {
        ::close(fd);
        return 0;
    }

    const uint8_t* src_ptr = static_cast<const uint8_t*>(src.data_ptr());
    const int64_t num_chunks = (total_bytes + kIoChunkBytes - 1) / kIoChunkBytes;
    const int64_t num_workers = std::min<int64_t>(threads, std::max<int64_t>(1, num_chunks));

    std::atomic<int64_t> next_chunk{0};
    std::atomic<int64_t> bytes_written{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string err_msg;

    auto worker_fn = [&]() {
        while (!failed.load(std::memory_order_relaxed)) {
            const int64_t chunk_idx = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk_idx >= num_chunks) {
                break;
            }
            const int64_t offset = chunk_idx * kIoChunkBytes;
            const int64_t end = std::min<int64_t>(offset + kIoChunkBytes, total_bytes);
            int64_t cur = offset;
            while (cur < end) {
                const ssize_t n = ::pwrite(
                    fd,
                    src_ptr + cur,
                    static_cast<size_t>(end - cur),
                    static_cast<off_t>(cur));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    const int err = errno;
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("pwrite failed at offset ") +
                                  std::to_string(cur) + ": " + std::strerror(err);
                    }
                    return;
                }
                if (n == 0) {
                    if (!failed.exchange(true, std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        err_msg = std::string("zero-byte pwrite at offset ") +
                                  std::to_string(cur);
                    }
                    return;
                }
                cur += static_cast<int64_t>(n);
                bytes_written.fetch_add(static_cast<int64_t>(n), std::memory_order_relaxed);
            }
        }
    };

    int fsync_err = 0;
    {
        ScopedGilReleaseIfHeld gil_release;
        if (num_workers <= 1) {
            worker_fn();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(num_workers));
            for (int64_t t = 0; t < num_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            for (auto& w : workers) {
                w.join();
            }
        }
        if (!failed.load(std::memory_order_relaxed)) {
            if (::fsync(fd) != 0) {
                fsync_err = errno;
            }
        }
        ::close(fd);
    }

    TORCH_CHECK(
        !failed.load(std::memory_order_relaxed),
        "qf_ple_pwrite_parallel('",
        path,
        "'): ",
        err_msg);
    TORCH_CHECK(
        fsync_err == 0,
        "qf_ple_pwrite_parallel('",
        path,
        "'): fsync failed: ",
        std::strerror(fsync_err));
    const int64_t total_written = bytes_written.load(std::memory_order_relaxed);
    TORCH_CHECK(
        total_written == total_bytes,
        "qf_ple_pwrite_parallel('",
        path,
        "'): short write (",
        total_written,
        " != ",
        total_bytes,
        ")");
    return total_written;
}
