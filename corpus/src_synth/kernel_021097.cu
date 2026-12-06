// task: Perform cooperative group reduction for batched MCTS value updates (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* values, int num_values) {
    extern __shared__ float s_values[];

    // Load shared memory
    int tid = threadIdx.x;
    long long global_id = (long long)blockIdx.x * blockDim.x + tid;
    if (global_id < num_values) {
        s_values[tid] = values[global_id];
    } else {
        s_values[tid] = 0.0f; // Initialize out-of-bounds with zero
    }
    __syncthreads();

    // Perform reduction within a block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_values[tid] += s_values[tid + s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    s_values[0] = tid; // Removed conditional and replaced with non-atomic write
}
