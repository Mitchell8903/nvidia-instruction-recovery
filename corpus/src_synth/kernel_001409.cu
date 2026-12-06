// task: Batched dot product for attention scores (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q [input query vectors], k [input key vectors], n [batch size], d [dimension]
// bounds: q and k must have dimensions [n, d] and be properly aligned in memory
// launch: 1 block per batch with d threads per block

__device__ float dot_product(float* q, float* k, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += q[i] * k[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* q, float* k, float* output, int n, int d) {
    const int batch_idx = blockIdx.x;
    const int thread_id = threadIdx.x;

    if (thread_id < d) {
        const int q_offset = batch_idx * d + thread_id;
        const int k_offset = batch_idx * d + thread_id;
        output[batch_idx] = dot_product(&q[q_offset], &k[k_offset], n);
        __syncthreads(); // Removed to introduce RAW race
    }
}
