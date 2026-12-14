// Standalone CUDA UVM & Hardware Access-Counter Migration Probe
// Build: nvcc -O3 -arch=sm_89 probes/test_uvm_actrs.cu -o test_uvm_actrs
// Run:   ./test_uvm_actrs

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

__global__ void touch_many(float * p, size_t n, int iters) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float acc = 0.0f;
        for (int k = 0; k < iters; ++k) {
            acc += p[idx] * 1.0001f;
        }
        if (acc == -12345.0f) {
            p[0] = acc;
        }
    }
}

static void print_vram(const char * tag) {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("%-48s free VRAM: %7.2f / %7.2f MiB\n",
                tag, free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));
}

static cudaError_t advise_loc(void * p, size_t sz, cudaMemoryAdvise advice, bool is_host, int dev) {
#if CUDART_VERSION >= 13000
    cudaMemLocation loc = {};
    loc.type = is_host ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    loc.id   = is_host ? 0 : dev;
    return cudaMemAdvise(p, sz, advice, loc);
#else
    return cudaMemAdvise(p, sz, advice, is_host ? cudaCpuDeviceId : dev);
#endif
}

int main() {
    cudaDeviceProp prop = {};
    cudaGetDeviceProperties(&prop, 0);

    int managed = 0, conc = 0, pageable = 0, host_pt = 0, direct_host = 0;
    cudaDeviceGetAttribute(&managed,     cudaDevAttrManagedMemory, 0);
    cudaDeviceGetAttribute(&conc,        cudaDevAttrConcurrentManagedAccess, 0);
    cudaDeviceGetAttribute(&pageable,    cudaDevAttrPageableMemoryAccess, 0);
    cudaDeviceGetAttribute(&host_pt,     cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0);
    cudaDeviceGetAttribute(&direct_host, cudaDevAttrDirectManagedMemAccessFromHost, 0);

    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("  managedMemory:                          %d\n", managed);
    std::printf("  concurrentManagedAccess:                %d\n", conc);
    std::printf("  pageableMemoryAccess (HMM/ATS):         %d\n", pageable);
    std::printf("  pageableMemoryAccessUsesHostPageTables: %d\n", host_pt);
    std::printf("  directManagedMemAccessFromHost:         %d\n\n", direct_host);

    cudaFree(0);
    const size_t bytes = 128ULL * 1024 * 1024; // 128 MiB
    const size_t n     = bytes / sizeof(float);

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);

    // 1. Managed memory initialized on CPU + SetAccessedBy(GPU0) (unpinned: tests Access Counter migration)
    print_vram("Start");
    float * m1 = nullptr;
    cudaMallocManaged((void **) &m1, bytes);
    std::memset(m1, 1, bytes); // first-touch in Host RAM
    print_vram("Managed after CPU memset (Host RAM)");
    advise_loc(m1, bytes, cudaMemAdviseSetAccessedBy, false, 0);
    print_vram("After SetAccessedBy(GPU0) (mapped, 0 migrated)");

    float ms = 0.0f;
    cudaEventRecord(s);
    touch_many<<<(n + 255) / 256, 256>>>(m1, n, 1);
    cudaEventRecord(e);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, s, e);
    std::printf("  1st pass (1 iter):   %.2f ms (%.2f GB/s)\n", ms, (bytes / 1e9) / (ms / 1e3));

    // Trigger > 256 accesses per page to exceed uvm_perf_access_counter_threshold (default 256)
    touch_many<<<(n + 255) / 256, 256>>>(m1, n, 512);
    cudaDeviceSynchronize();
    print_vram("After 512 GPU iters (Access Counter test)");

    cudaEventRecord(s);
    touch_many<<<(n + 255) / 256, 256>>>(m1, n, 1);
    cudaEventRecord(e);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, s, e);
    std::printf("  Post-512 pass (1):   %.2f ms (%.2f GB/s)\n\n", ms, (bytes / 1e9) / (ms / 1e3));
    cudaFree(m1);

    // 2. HMM system-allocated memory + SetAccessedBy(GPU0)
    float * h1 = (float *) aligned_alloc(4096, bytes);
    std::memset(h1, 1, bytes);
    cudaError_t eh = advise_loc(h1, bytes, cudaMemAdviseSetAccessedBy, false, 0);
    std::printf("HMM SetAccessedBy(GPU0): %s\n", cudaGetErrorString(eh));
    touch_many<<<(n + 255) / 256, 256>>>(h1, n, 512);
    cudaDeviceSynchronize();
    print_vram("HMM after 512 GPU iters");

    cudaEventRecord(s);
    touch_many<<<(n + 255) / 256, 256>>>(h1, n, 1);
    cudaEventRecord(e);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, s, e);
    std::printf("  HMM post-512 (1):    %.2f ms (%.2f GB/s)\n", ms, (bytes / 1e9) / (ms / 1e3));
    std::free(h1);

    return 0;
}
