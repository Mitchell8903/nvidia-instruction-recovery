// task: Perform warp-level reduce-by-key for node groups (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* values, float* keys, int* results, int n, int group_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_idx = (long long)bid * group_size + tid;

    __shared__ float shared_values[32];
    __shared__ float shared_keys[32];

    // Load data into shared memory
    if (global_idx < n) {
        shared_values[tid] = values[global_idx];
        shared_keys[tid] = keys[global_idx];
    } else {
        shared_values[tid] = 0.0f;
        shared_keys[tid] = -1.0f; // Invalid key to indicate out-of-bounds
    }

    __syncthreads();

    // Warp-level reduce-by-key within a warp
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            int other_idx = tid + s;
            shared_values[tid] += shared_values[other_idx]; // Removed atomicAdd, introduced WAW race
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        results[bid] = shared_values[0];
    }
}
