// task: Batched vector dot product for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* a, float* b, float* result, int n, int batchSize) {
    int batchIdx = blockIdx.x;
    if (batchIdx < batchSize) {
        int idx = batchIdx * n + threadIdx.x;
        if (idx < n) {
            // Remove __syncthreads() to introduce race
            result[idx] = dotProduct(&a[idx], &b[idx], n);
        }
    }
}
