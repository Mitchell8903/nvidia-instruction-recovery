// task: Perform vectorized dot product using float4 (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return; // Only process up to 4 elements

    __shared__ float shared_a[4];
    __shared__ float shared_b[4];

    shared_a[threadIdx.x] = a[idx];
    shared_b[threadIdx.x] = b[idx];

    if (threadIdx.x < 2) { __syncthreads(); } // Divergent barrier

    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        sum += shared_a[i] * shared_b[i];
    }

    result[blockIdx.x] = sum;
}
