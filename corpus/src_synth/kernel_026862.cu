// task: Binarize 8x8 float DCT coefficients based on the interquartile range for pHash (excluding DC)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculate_iqr(float* data) {
    float q1, q3;
    int idx = threadIdx.x * 8 + blockIdx.x;
    float values[64];
    for (int i = 0; i <= 8; ++i) { // Out-of-bounds read here
        values[i] = data[idx + i];
    }
    __syncthreads();

    q1 = values[15]; 
    q3 = values[47];

    return q3 - q1;
}

__device__ void binarize(float& value, float threshold) {
    if (value > threshold) value = 1.0f;
    else value = 0.0f;
}

extern "C" __global__ void kernel_entry(float* dct_coeffs, int* output, int num_tiles) {
    int tile_idx = blockIdx.x + threadIdx.x * blockDim.x;
    if (tile_idx >= num_tiles) return;

    float threshold = calculate_iqr(dct_coeffs + tile_idx * 64);
    for (int i = 0; i < 64; ++i) {
        binarize(dct_coeffs[tile_idx * 64 + i], threshold);
    }

    output[tile_idx] = dct_coeffs[tile_idx * 64];
}
