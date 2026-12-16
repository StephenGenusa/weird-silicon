// Pure C++ CUDA/cuBLAS FP16 Tensor Core MLP Baseline + GPU uint8->SWAR Bit-Packer (1/2/3 thresh)
// + Bandwidth-Bound LLM-Decode Co-Execution Kernel (SM86, MIT License)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>

// 1. Ultra-fast Coalesced 32x32 SMEM-Transpose GPU raw uint8 [N, 784] -> warp-tiled SWAR bit-sliced uint32
__global__ void pack_u8_to_swar_kernel(
    const uint8_t* __restrict__ img_u8,
    uint32_t* __restrict__ out_swar,
    int num_samples,
    int num_words,
    int n_thresh,
    uint8_t t0,
    uint8_t t1,
    uint8_t t2
) {
    // Each block packs 32 samples (1 SWAR word w) x 32 consecutive pixels (p0..p0+31)
    __shared__ uint8_t tile[32][33];
    int w = blockIdx.x;
    int p0 = blockIdx.y * 32;
    int tx = threadIdx.x; // 0..31
    int ty = threadIdx.y; // 0..7 -> 4 rows per thread

    int base_s = w * 32;
    #pragma unroll
    for (int r = ty; r < 32; r += 8) {
        int s = base_s + r;
        int p = p0 + tx;
        tile[r][tx] = (s < num_samples && p < 784) ? img_u8[(size_t)s * 784u + (size_t)p] : 0;
    }
    __syncthreads();

    // First warp (ty == 0): each thread tx handles pixel p = p0 + tx across all 32 samples!
    if (ty == 0) {
        int p = p0 + tx;
        if (p < 784) {
            uint32_t m0 = 0u, m1 = 0u, m2 = 0u;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                uint8_t v = tile[r][tx];
                if (v > t0) m0 |= (1u << r);
                if (n_thresh >= 2 && v > t1) m1 |= (1u << r);
                if (n_thresh >= 3 && v > t2) m2 |= (1u << r);
            }
            int warp_id = w >> 5;
            int lane_id = w & 31;
            size_t n_in = (size_t)784u * (size_t)n_thresh;
            size_t warp_base = (size_t)warp_id * n_in * 32u + (size_t)lane_id;
            out_swar[warp_base + (size_t)p * 32u] = m0;
            if (n_thresh >= 2) out_swar[warp_base + (size_t)(p + 784) * 32u] = m1;
            if (n_thresh >= 3) out_swar[warp_base + (size_t)(p + 1568) * 32u] = m2;
        }
    }
}

extern "C" float bench_pack_u8_to_swar_ms(
    const uint8_t* d_img_u8,
    uint32_t* d_out_swar,
    int num_samples,
    int n_thresh,
    uint8_t t0,
    uint8_t t1,
    uint8_t t2,
    int warmup,
    int iters
) {
    int num_words = (num_samples + 31) / 32;
    dim3 block(32, 8);
    dim3 grid(num_words, (784 + 31) / 32);
    for (int i = 0; i < warmup; ++i) {
        pack_u8_to_swar_kernel<<<grid, block>>>(d_img_u8, d_out_swar, num_samples, num_words, n_thresh, t0, t1, t2);
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        pack_u8_to_swar_kernel<<<grid, block>>>(d_img_u8, d_out_swar, num_samples, num_words, n_thresh, t0, t1, t2);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / (float)iters;
}

// 2. Pure C++ cuBLAS FP16 Tensor Core 3-layer MLP (784 -> H1 -> H2 -> 10) + Bias + ReLU + Argmax
__global__ void bias_relu_fp16_kernel(__half* __restrict__ y, const __half* __restrict__ b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int c = idx % cols;
    float v = __half2float(y[idx]) + __half2float(b[c]);
    y[idx] = __float2half(v > 0.0f ? v : 0.0f);
}

__global__ void bias_argmax10_fp16_kernel(
    const __half* __restrict__ y,
    const __half* __restrict__ b,
    uint8_t* __restrict__ out_pred,
    int rows
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const __half* row = y + (size_t)r * 10u;
    float best_v = __half2float(row[0]) + __half2float(b[0]);
    uint8_t best_c = 0;
    for (int c = 1; c < 10; ++c) {
        float v = __half2float(row[c]) + __half2float(b[c]);
        if (v > best_v) {
            best_v = v;
            best_c = (uint8_t)c;
        }
    }
    out_pred[r] = best_c;
}

struct CublasMLP {
    cublasHandle_t handle;
    int h1, h2;
    __half *w1, *b1, *w2, *b2, *w3, *b3;
};

extern "C" void* cublas_mlp_create(
    int h1, int h2,
    const __half* d_w1, const __half* d_b1,
    const __half* d_w2, const __half* d_b2,
    const __half* d_w3, const __half* d_b3
) {
    CublasMLP* m = new CublasMLP();
    cublasCreate(&m->handle);
    cublasSetMathMode(m->handle, CUBLAS_TENSOR_OP_MATH);
    m->h1 = h1; m->h2 = h2;
    m->w1 = const_cast<__half*>(d_w1); m->b1 = const_cast<__half*>(d_b1);
    m->w2 = const_cast<__half*>(d_w2); m->b2 = const_cast<__half*>(d_b2);
    m->w3 = const_cast<__half*>(d_w3); m->b3 = const_cast<__half*>(d_b3);
    return (void*)m;
}

extern "C" void cublas_mlp_destroy(void* ptr) {
    CublasMLP* m = reinterpret_cast<CublasMLP*>(ptr);
    cublasDestroy(m->handle);
    delete m;
}

static void cublas_mlp_step(
    CublasMLP* m,
    const __half* d_x,
    __half* d_a1,
    __half* d_a2,
    __half* d_logits,
    uint8_t* d_pred,
    int batch,
    cudaStream_t stream
) {
    cublasSetStream(m->handle, stream);
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);

    cublasGemmEx(
        m->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        m->h1, batch, 784,
        &alpha, m->w1, CUDA_R_16F, 784,
        d_x, CUDA_R_16F, 784,
        &beta, d_a1, CUDA_R_16F, m->h1,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    int n1 = batch * m->h1;
    bias_relu_fp16_kernel<<<(n1 + 255) / 256, 256, 0, stream>>>(d_a1, m->b1, batch, m->h1);

    cublasGemmEx(
        m->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        m->h2, batch, m->h1,
        &alpha, m->w2, CUDA_R_16F, m->h1,
        d_a1, CUDA_R_16F, m->h1,
        &beta, d_a2, CUDA_R_16F, m->h2,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    int n2 = batch * m->h2;
    bias_relu_fp16_kernel<<<(n2 + 255) / 256, 256, 0, stream>>>(d_a2, m->b2, batch, m->h2);

    cublasGemmEx(
        m->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        10, batch, m->h2,
        &alpha, m->w3, CUDA_R_16F, m->h2,
        d_a2, CUDA_R_16F, m->h2,
        &beta, d_logits, CUDA_R_16F, 10,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    bias_argmax10_fp16_kernel<<<(batch + 255) / 256, 256, 0, stream>>>(d_logits, m->b3, d_pred, batch);
}

extern "C" float cublas_mlp_bench_ms(
    void* ptr,
    const __half* d_x,
    __half* d_a1,
    __half* d_a2,
    __half* d_logits,
    uint8_t* d_pred,
    int batch,
    int warmup,
    int iters,
    void* stream_ptr
) {
    CublasMLP* m = reinterpret_cast<CublasMLP*>(ptr);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    for (int i = 0; i < warmup; ++i) {
        cublas_mlp_step(m, d_x, d_a1, d_a2, d_logits, d_pred, batch, stream);
    }
    cudaStreamSynchronize(stream);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) {
        cublas_mlp_step(m, d_x, d_a1, d_a2, d_logits, d_pred, batch, stream);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / (float)iters;
}

extern "C" void cublas_mlp_launch_stream(
    void* ptr,
    const __half* d_x,
    __half* d_a1,
    __half* d_a2,
    __half* d_logits,
    uint8_t* d_pred,
    int batch,
    int reps,
    void* stream_ptr
) {
    CublasMLP* m = reinterpret_cast<CublasMLP*>(ptr);
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    for (int i = 0; i < reps; ++i) {
        cublas_mlp_step(m, d_x, d_a1, d_a2, d_logits, d_pred, batch, stream);
    }
}

// 3. Heavy GDDR6X Bandwidth-Bound LLM-Decode Kernel (Streaming 256 MB FP16 Weight Slab)
__global__ void llm_decode_stream_kernel(
    const float4* __restrict__ weights,
    float* __restrict__ out,
    size_t n_vec4
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n_vec4; i += stride) {
        float4 v = weights[i];
        acc += (v.x + v.y) + (v.z + v.w);
    }
    if (tid < (size_t)gridDim.x * blockDim.x) {
        out[tid] = acc;
    }
}

extern "C" void launch_llm_decode_stream(
    const void* d_weights,
    float* d_out,
    size_t n_vec4,
    int reps,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    for (int i = 0; i < reps; ++i) {
        llm_decode_stream_kernel<<<328, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(d_weights), d_out, n_vec4
        );
    }
}
