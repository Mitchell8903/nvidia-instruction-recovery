// task: Batched computation of X^T y for multiple mini-batches (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ __forceinline__ float dotProduct(float* x, float* y, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* result, int batch_size, int features_per_batch) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float dot = 0.0f;
        for (int i = 0; i <= features_per_batch; ++i) { // Change '<' to '<='
            dot += x[idx * features_per_batch + i] * y[i];
        }
        result[idx] = dot;
    }
}
