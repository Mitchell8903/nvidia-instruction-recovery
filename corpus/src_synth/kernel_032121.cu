// task: Aggregate vehicle utilization (float, block-level sum reduction).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to array of floats representing vehicle utilization, n: number of elements in the array
// bounds: n must be a positive integer
// launch: grid size * block size must be at least n

__device__ float reduce_block(float* data, int tid) {
    __shared__ float s_data[256];
    s_data[tid] = (tid < 256) ? data[tid] : 0.0f;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s]; // Changed atomicAdd to non-atomic write
        }
        __syncthreads();
    }

    return s_data[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        output[tid] = input[gid];
    }

    float block_sum = reduce_block(output, tid);
    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x] = block_sum; // Removed if (threadIdx.x == 0) guard
    }
}
