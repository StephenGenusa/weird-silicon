// cuda_vmm_probe.cu: Probe real CUDA Virtual Memory Management (VMM) granularity
// and page-swap latency on RTX 3090 (CUDA_VISIBLE_DEVICES=1).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK_CU(call)                                                         \
    do {                                                                       \
        CUresult err = (call);                                                 \
        if (err != CUDA_SUCCESS) {                                             \
            const char *s = NULL;                                              \
            cuGetErrorString(err, &s);                                         \
            fprintf(stderr, "CUDA Driver error at %s:%d: %d (%s)\n",           \
                    __FILE__, __LINE__, (int)err, s ? s : "unknown");          \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_RT(call)                                                         \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Runtime error at %s:%d: %s\n",               \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

int main(void) {
    CHECK_CU(cuInit(0));
    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, 0));

    char name[256] = {0};
    CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));

    int vmm_supported = 0;
    CHECK_CU(cuDeviceGetAttribute(&vmm_supported,
                                  CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                  dev));

    int driver_ver = 0;
    CHECK_CU(cuDriverGetVersion(&driver_ver));

    CUcontext ctx;
    CHECK_CU(cuCtxCreate(&ctx, 0, dev));

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;

    size_t gran_min = 0, gran_rec = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran_min, &prop,
                                           CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CHECK_CU(cuMemGetAllocationGranularity(&gran_rec, &prop,
                                           CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

    printf("=== CUDA VMM Granularity Probe ===\n");
    printf("Device (visible 0): %s\n", name);
    printf("CUDA Driver Version: %d\n", driver_ver);
    printf("VMM Supported: %d\n", vmm_supported);
    printf("CU_MEM_ALLOC_GRANULARITY_MINIMUM:     %zu bytes (%.2f KiB, %.2f MiB)\n",
           gran_min, gran_min / 1024.0, gran_min / (1024.0 * 1024.0));
    printf("CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: %zu bytes (%.2f KiB, %.2f MiB)\n",
           gran_rec, gran_rec / 1024.0, gran_rec / (1024.0 * 1024.0));

    const size_t cpu_page = 4096;
    const size_t bf16_bytes = 2;
    const size_t qwen8b_gate_bytes = 12288ULL * 4096ULL * bf16_bytes; // 96 MiB
    const size_t qwen8b_row_bytes = 4096ULL * bf16_bytes;             // 8 KiB
    printf("\n=== Comparison vs Linux CPU 4-KiB MMU (Qwen3-8B gate_proj = 96 MiB) ===\n");
    printf("CPU 4-KiB page:  %zu BF16 weights = %.2f rows -> %zu pages per gate_proj\n",
           cpu_page / bf16_bytes, (double)cpu_page / qwen8b_row_bytes,
           qwen8b_gate_bytes / cpu_page);
    printf("GPU VMM granule: %zu BF16 weights = %.2f rows -> %zu granules per gate_proj\n",
           gran_min / bf16_bytes, (double)gran_min / qwen8b_row_bytes,
           qwen8b_gate_bytes / gran_min);
    printf("Granularity ratio (GPU VMM / CPU 4-KiB): %zux coarser\n",
           gran_min / cpu_page);

    // Live VMM swap proof: allocate 2 physical granules, map [H0, H1], then remap to [H1, H0]
    CUmemGenericAllocationHandle h0, h1;
    CHECK_CU(cuMemCreate(&h0, gran_min, &prop, 0));
    CHECK_CU(cuMemCreate(&h1, gran_min, &prop, 0));

    CUdeviceptr va_base = 0;
    CHECK_CU(cuMemAddressReserve(&va_base, 2 * gran_min, 0, 0, 0));

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    CHECK_CU(cuMemMap(va_base, gran_min, 0, h0, 0));
    CHECK_CU(cuMemMap(va_base + gran_min, gran_min, 0, h1, 0));
    CHECK_CU(cuMemSetAccess(va_base, 2 * gran_min, &access, 1));

    // Write distinct sentinel patterns to h0 and h1
    CHECK_RT(cudaMemset((void *)va_base, 0xAA, gran_min));
    CHECK_RT(cudaMemset((void *)(va_base + gran_min), 0x55, gran_min));
    CHECK_RT(cudaDeviceSynchronize());

    // Measure VMM swap latency (unmap + remap swapped + setAccess) over 50 iterations
    double total_us = 0.0;
    int iters = 50;
    int swapped = 0;
    for (int i = 0; i < iters; i++) {
        double t0 = now_us();
        CHECK_CU(cuMemUnmap(va_base, gran_min));
        CHECK_CU(cuMemUnmap(va_base + gran_min, gran_min));
        if (!swapped) {
            CHECK_CU(cuMemMap(va_base, gran_min, 0, h1, 0));
            CHECK_CU(cuMemMap(va_base + gran_min, gran_min, 0, h0, 0));
        } else {
            CHECK_CU(cuMemMap(va_base, gran_min, 0, h0, 0));
            CHECK_CU(cuMemMap(va_base + gran_min, gran_min, 0, h1, 0));
        }
        CHECK_CU(cuMemSetAccess(va_base, 2 * gran_min, &access, 1));
        total_us += (now_us() - t0);
        swapped = !swapped;
    }

    // Ensure final state is swapped [h1=0x55, h0=0xAA]
    if (!swapped) {
        CHECK_CU(cuMemUnmap(va_base, gran_min));
        CHECK_CU(cuMemUnmap(va_base + gran_min, gran_min));
        CHECK_CU(cuMemMap(va_base, gran_min, 0, h1, 0));
        CHECK_CU(cuMemMap(va_base + gran_min, gran_min, 0, h0, 0));
        CHECK_CU(cuMemSetAccess(va_base, 2 * gran_min, &access, 1));
        swapped = 1;
    }

    unsigned char b0 = 0, b1 = 0;
    CHECK_RT(cudaMemcpy(&b0, (void *)va_base, 1, cudaMemcpyDeviceToHost));
    CHECK_RT(cudaMemcpy(&b1, (void *)(va_base + gran_min), 1, cudaMemcpyDeviceToHost));
    printf("\n=== Live CUDA VMM 2-Granule Swap Verification ===\n");
    printf("After swap: slot0=0x%02X (expected 0x55), slot1=0x%02X (expected 0xAA) -> %s\n",
           b0, b1, (b0 == 0x55 && b1 == 0xAA) ? "PASS" : "FAIL");
    printf("Mean 1-pair (2x 2-MiB) VMM swap latency: %.2f us (%.4f ms)\n",
           total_us / iters, (total_us / iters) / 1000.0);

    CHECK_CU(cuMemUnmap(va_base, 2 * gran_min));
    CHECK_CU(cuMemAddressFree(va_base, 2 * gran_min));
    CHECK_CU(cuMemRelease(h0));
    CHECK_CU(cuMemRelease(h1));
    CHECK_CU(cuCtxDestroy(ctx));
    return (b0 == 0x55 && b1 == 0xAA) ? 0 : 2;
}
