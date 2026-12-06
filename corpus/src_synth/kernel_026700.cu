// task: Binarize 8x8 float DCT coefficients based on their standard deviation for 64-bit pHash
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_stdev(float* data, int size) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i <= size; ++i) { // Change from 'i < size' to 'i <= size'
        sum += data[i];
        sum_sq += data[i] * data[i];
    }
    __syncthreads();
    float avg = sum / size;
    float var = (sum_sq - sum * sum / size) / size;
    return sqrtf(var);
}

extern "C" __global__ void kernel_entry(float* dst, float* src, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float stdev = calculate_stdev(&src[idx], 64);
        float threshold = 0.5f; // pHash threshold
        dst[idx] = stdev > threshold ? 1.0f : 0.0f;
    }
}
