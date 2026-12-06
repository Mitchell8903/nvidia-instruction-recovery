// task: Binarize 16x16 LL subband coefficients based on their median for 128-bit wHash
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculate_median(float a, float b, float c) {
    if (a > b) return fmaxf(a, fminf(b, c));
    else return fmaxf(b, fminf(a, c));
}

extern "C" __global__ void kernel_entry(
    float* subband_coeffs,
    int num_blocks,
    int block_size
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16 * 16) return;

    // Calculate median for the current tile
    __shared__ float shared_coeffs[16][16];
    shared_coeffs[threadIdx.y][threadIdx.x] = subband_coeffs[idx];
    __syncthreads();

    int count = blockDim.x * blockDim.y;
    if (blockDim.x < 16) {
        for (int i = blockDim.x; i < 16; ++i) {
            if (idx + i * blockDim.x < num_blocks * block_size) {
                shared_coeffs[threadIdx.y][i] = subband_coeffs[idx + i * blockDim.x];
            } else {
                shared_coeffs[threadIdx.y][i] = 0.0f;
            }
        }
    }
    __syncthreads();

    float tile_median = calculate_median(
        shared_coeffs[0][threadIdx.x],
        shared_coeffs[1][threadIdx.x],
        shared_coeffs[2][threadIdx.x]
    );
    for (int i = 3; i < 16; ++i) {
        tile_median = calculate_median(tile_median, shared_coeffs[i][threadIdx.x], 0.0f);
    }
    __syncthreads();

    // Binarize the subband coefficients based on the median
    if (subband_coeffs[idx] > tile_median) {
        subband_coeffs[idx] = 1.0f;
    } else {
        subband_coeffs[idx] = -1.0f;
    }
}
