// task: Perform warp-level prefix sum on path segment costs (float, __shfl_sync).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cost[] - input array of path segment costs
// bounds: cost is a pointer to an array of length N
// launch: gridDim.x * blockDim.x should be >= N

__device__ float warp_prefix_sum(float x) {
    for (int offset = 1; offset < 32; offset *= 2) {
        float y = __shfl_sync(0xFFFFFFFF, x, offset);
        if ((offset + threadIdx.x) < 32) {
            x += y;
        }
    }
    return x;
}

extern "C" __global__ void kernel_entry(float* cost) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * blockDim.x + tid;

    // Load data into shared memory
    if (idx < gridDim.x * blockDim.x) {
        sdata[tid] = cost[idx];
    }
    __syncthreads();

    // Perform warp-level prefix sum
    float sum = sdata[tid];
    sum = warp_prefix_sum(sum);

    // Store the result back to global memory
    cost[bid] = sum;  // Removed the if (tid == 0) guard
}
