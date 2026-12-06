// task: Build a shared memory bucket queue for float event priorities (warp-level atomics)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* priorities, int* bucket_counts, float* output) {
    const int warpSize = 32;
    const int tid = threadIdx.x % warpSize;
    const int bid = blockIdx.x;

    // Local memory for shared bucket queue
    __shared__ float bucket[warpSize];

    // Load priority into local memory
    int global_idx = bid * blockDim.x + threadIdx.x;
    if (global_idx < gridDim.x * blockDim.x) {
        bucket[tid] = priorities[global_idx];
    }

    // Reduce within warp to get the maximum priority
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            bucket[tid] = fmaxf(bucket[tid], bucket[tid + s]);
        }
    }

    __syncthreads(); // Remove this barrier

    // Write result to output
    if (tid == 0) {
        atomicAdd(&bucket_counts[bid], 1);
        output[bid] = bucket[0];
    }
}
