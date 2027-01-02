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
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr size_t kHugePageBytes = 2ULL << 20;          // 2 MiB x86_64 PMD hugepage
constexpr size_t kDefaultPinChunkBytes = 2ULL << 30;   // 2 GiB parallel cudaHostRegister chunk
constexpr size_t kDefaultPinThreads = 8;               // 8 threads for parallel cudaHostRegister
constexpr int64_t kIoChunkBytes = 64LL << 20;          // 64 MiB parallel I/O stripe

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

size_t resolve_env_size(const char* name, size_t default_val, size_t min_val, size_t max_val) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return default_val;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0') {
        return default_val;
    }
    const size_t val = static_cast<size_t>(parsed);
    return std::max<size_t>(min_val, std::min<size_t>(max_val, val));
}

bool parallel_cuda_host_register(
    void* aligned_ptr,
    size_t alloc_bytes,
    size_t align_bytes,
    unsigned int flags,
    size_t chunk_bytes,
    size_t pin_threads,
    int cuda_dev,
    std::vector<void*>& registered_chunks_out) {
    registered_chunks_out.clear();
    if (aligned_ptr == nullptr || alloc_bytes == 0) {
        return false;
    }

    const size_t step = round_up(std::max<size_t>(chunk_bytes, align_bytes), align_bytes);
    std::vector<std::pair<void*, size_t>> chunks;
    chunks.reserve((alloc_bytes + step - 1) / step);
    auto* base = static_cast<uint8_t*>(aligned_ptr);
    for (size_t off = 0; off < alloc_bytes; off += step) {
        const size_t len = std::min<size_t>(step, alloc_bytes - off);
        chunks.emplace_back(static_cast<void*>(base + off), len);
    }

    std::vector<uint8_t> ok_flags(chunks.size(), 0);
    const size_t num_workers = std::min<size_t>(
        std::max<size_t>(1, pin_threads), std::max<size_t>(1, chunks.size()));
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};

    auto worker = [&]() {
        if (cuda_dev >= 0) {
            (void)cudaSetDevice(cuda_dev);
        }
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= chunks.size()) {
                break;
            }
            cudaError_t err = cudaHostRegister(chunks[idx].first, chunks[idx].second, flags);
            if (err == cudaSuccess) {
                ok_flags[idx] = 1;
            } else {
                (void)cudaGetLastError();
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };

    if (num_workers <= 1) {
        worker();
    } else {
        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        for (size_t t = 0; t < num_workers; ++t) {
            workers.emplace_back(worker);
        }
        for (auto& w : workers) {
            w.join();
        }
    }

    if (failed.load(std::memory_order_relaxed)) {
        // Cleanly unregister every chunk that succeeded so no pinned memory leaks.
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (ok_flags[i] != 0) {
                cudaError_t uerr = cudaHostUnregister(chunks[i].first);
                if (uerr != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
        }
        return false;
    }

    registered_chunks_out.reserve(chunks.size());
    for (const auto& c : chunks) {
        registered_chunks_out.push_back(c.first);
    }
    return true;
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
    std::vector<void*> registered_chunks;
    void* cuda_host_ptr = nullptr;

    const size_t pin_threads = resolve_env_size("QUASAR_PLE_PIN_THREADS", kDefaultPinThreads, 1, 16);
    const size_t pin_chunk_mb = resolve_env_size(
        "QUASAR_PLE_PIN_CHUNK_MB", kDefaultPinChunkBytes >> 20, 64, 16384);
    const size_t pin_chunk_bytes = pin_chunk_mb << 20;

    {
        ScopedGilReleaseIfHeld gil_release;

        int cuda_dev = -1;
        if (cudaGetDevice(&cuda_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            cuda_dev = -1;
        }

        bool used_hugetlb = false;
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
            used_hugetlb = true;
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
            // Pre-fault anonymous pages lock-free in parallel before cudaHostRegister so
            // kernel page allocation + zeroing runs across CPU cores outside driver locks.
            if (used_hugetlb || use_thp_touch) {
                parallel_touch_pages(aligned_ptr, alloc_bytes, kHugePageBytes, 16);
            } else if (alloc_bytes >= (64ULL << 20)) {
                parallel_touch_pages(aligned_ptr, alloc_bytes, page_size, 16);
            }

            // Parallel chunked cudaHostRegister (default 8 threads x 2 GiB aligned chunks)
            // with clean partial-failure unregistration and single-call fallback.
            registered_mmap = parallel_cuda_host_register(
                aligned_ptr,
                alloc_bytes,
                align_bytes,
                cudaHostRegisterDefault,
                pin_chunk_bytes,
                pin_threads,
                cuda_dev,
                registered_chunks);
            if (!registered_mmap) {
                registered_mmap = parallel_cuda_host_register(
                    aligned_ptr,
                    alloc_bytes,
                    align_bytes,
                    cudaHostRegisterMapped,
                    pin_chunk_bytes,
                    pin_threads,
                    cuda_dev,
                    registered_chunks);
            }
            if (!registered_mmap && alloc_bytes > pin_chunk_bytes) {
                cudaError_t err = cudaHostRegister(aligned_ptr, alloc_bytes, cudaHostRegisterDefault);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    err = cudaHostRegister(aligned_ptr, alloc_bytes, cudaHostRegisterMapped);
                }
                if (err == cudaSuccess) {
                    registered_chunks.clear();
                    registered_chunks.push_back(aligned_ptr);
                    registered_mmap = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (!registered_mmap) {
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
        auto chunks_ptr = std::make_shared<std::vector<void*>>(std::move(registered_chunks));
        auto deleter = [chunks_ptr, raw_ptr, raw_bytes](void*) {
            if (chunks_ptr != nullptr) {
                for (void* chunk_p : *chunks_ptr) {
                    if (chunk_p != nullptr) {
                        cudaError_t uerr = cudaHostUnregister(chunk_p);
                        if (uerr != cudaSuccess) {
                            (void)cudaGetLastError();
                        }
                    }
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
