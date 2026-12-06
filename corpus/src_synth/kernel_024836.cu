// task: Batch-wise calculation of Sum of Squared Errors (SSE) for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ errors,  // Input: array of errors
    float* __restrict__ sse,     // Output: SSE for each batch
    int num_batches             // Number of batches
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_batches) return;

    float local_sse = 0.0f;
    for (int i = 0; i < 1024; ++i) {  // Assuming each batch has at least 1024 elements
        int global_idx = idx * 1024 + i;
        if (global_idx >= num_batches * 1024) break;
        local_sse += errors[global_idx] * errors[global_idx];
    }

    // Reduce to shared memory
    __shared__ float sse_shared[512];
    int tid = threadIdx.x;
    sse_shared[tid] = local_sse;  // Original line
//    atomicAdd(&sse_shared[tid], local_sse);  // Removed atomicAdd for WAW race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sse_shared[tid] += sse_shared[tid + s];
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) sse[idx] = sse_shared[0];  // Original line
//    atomicExch(&sse[idx], sse_shared[0]);  // Removed atomicExch for WAW race
}
