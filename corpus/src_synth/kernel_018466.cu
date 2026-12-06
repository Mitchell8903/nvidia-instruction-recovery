// task: Weighted sum of vectors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ output, const float* __restrict__ weights, const float* __restrict__ vectors, int num_vectors, int vector_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors * vector_length) return;

    float sum = 0.0f;
    for (int i = 0; i < vector_length; ++i) {
        sum += weights[idx * vector_length + i] * vectors[idx * vector_length + i];
    }

    // Injected barrier-divergence bug
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only half the threads execute the barrier

    output[idx] = sum;
}
