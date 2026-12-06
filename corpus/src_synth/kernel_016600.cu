// task: Perform a warp-level reduction to find minimum `float` future event time among threads, then update a shared memory variable.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float warp_min(float a, float b) {
    if (b < a) return b;
    return a;
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[tid] = input[gid];
    __syncthreads();

    // Warp-level reduction to find minimum in a warp
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = warp_min(sdata[tid], sdata[tid + s]);
        }
    }

    // Write result from warp leader to global memory
    __syncthreads(); // Remove this synchronization barrier
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
