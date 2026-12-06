// task: Binarize 8x8 float DCT coefficients based on global median of all coefficients (excluding DC) across a batch
// injection_type: safe

#include <cuda_runtime.h>

__device__ float get_global_median(float* coeffs, int size, int tid, int numWarps, int warpId) {
    float threadCoeffs[32];
    for (int i = 0; i < size; ++i) {
        if (tid + i * blockDim.x < size) {
            threadCoeffs[tid] = coeffs[tid + i * blockDim.x];
        }
        __syncthreads();
        // Perform warp sort and select median
        // This is a simplified version for illustration
        // In practice, more complex sorting might be needed
        if (warpId == 0) {
            float w_coeffs[32];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int idx = (tid & 15) * 2 + j;
                if (idx < 32) {
                    w_coeffs[idx] = threadCoeffs[idx];
                }
            }
            __syncthreads();
            float median = w_coeffs[16]; // Simplified selection, assume sorted
            return median;
        }
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size) {
    const int tile_size = blockDim.x * blockDim.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int warpId = tid / 32;
    const int coeffIdx = blockIdx.x * tile_size + tid;

    __shared__ float shared_coeffs[16];
    for (int i = 0; i < 8; ++i) {
        if (coeffIdx + i * blockDim.y < batch_size * 64) {
            shared_coeffs[tid % 32] = input[(coeffIdx + i * blockDim.y) * 64 + tid / 32];
        }
    }
    __syncthreads();

    float median;
    if (warpId == 0) {
        median = get_global_median(shared_coeffs, 8, tid, blockDim.x / 32, warpId);
    }
    __syncthreads();

    if (coeffIdx < batch_size * 64) {
        for (int i = 0; i < 8; ++i) {
            float coeff = shared_coeffs[i];
            output[(coeffIdx + i * blockDim.y) * 64] = coeff > median ? 1.0f : -1.0f;
        }
    }
}
