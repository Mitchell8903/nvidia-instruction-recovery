// task: Calculate mean of 16x16 float grid using segmented scan for parallel prefix sum on sub-blocks
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float segment_sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float shared[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = blockDim.x * blockIdx.x + threadIdx.x;

    if (gid >= n) return;

    shared[tid] = input[gid];
    // Remove the sync here
    // __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = segment_sum(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    output[gid] = shared[0];
}
