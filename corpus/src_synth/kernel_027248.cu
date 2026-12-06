// task: Fused 8x8 Forward DCT and coefficient accumulation for variance statistics (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data array, out: output accumulator array, size: number of elements
// bounds: size must be a multiple of 64
// launch: gridDim.x * blockDim.x >= (size / 64), blockDim.x = 32 or 64

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize shared memory
    __shared__ float smem[512];
    smem[threadIdx.x] = 0.0f;
    __syncthreads();

    // Load data into shared memory
    const int block_idx = idx / 64 * 8;
    const int smem_idx = (threadIdx.y % 8) * 32 + threadIdx.x;
    if (idx < size) {
        smem[smem_idx] = in[block_idx + (threadIdx.y / 8) * 64 + (threadIdx.y % 8) * 8 + (idx - block_idx)];
    }
    __syncthreads();

    // Perform DCT on shared memory
    for (int k = 1; k <= 7; ++k) {
        smem[smem_idx] += cosf((2.0f * threadIdx.x + 1.0f) * k * M_PI / 64.0f) * smem[smem_idx - k * 32];
    }
    __syncthreads();

    // Accumulate results into global memory
    if (idx < size) {
        out[idx] = smem[smem_idx]; // WAW data race vulnerability introduced here
    }
}
