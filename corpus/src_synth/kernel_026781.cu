// task: Binarize 8x8 float DCT coefficients based on global mean of their absolute values for pHash
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_mean(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += fabs(data[i]);
    }
    return sum / size;
}

extern "C" __global__ void kernel_entry(float* dct_coeffs, char* output, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    float local_mean = calculate_mean(&dct_coeffs[idx], 8);
    // Removed __syncthreads() here
    for (int j = 0; j < 8; ++j) {
        output[(idx / 8) * stride + idx % 8] = dct_coeffs[idx + j] > local_mean;
    }
}
