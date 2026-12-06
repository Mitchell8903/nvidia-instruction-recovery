// task: Perform a block-level scan (prefix sum) on fitness values for selection.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* d_fitness - input fitness array, char* d_mask - mask to apply, int n - number of elements
// bounds: n > 0, all elements in d_fitness and d_mask are valid
// launch: (n + blockDim.x - 1) / blockDim.x blocks, 1 thread per block

__device__ float warp_prefix_sum(float value, unsigned tid) {
    __shared__ float sdata[32];
    sdata[tid] = value;
    __syncthreads();

    for (int s = 1; s < 32; s *= 2) {
        if (tid >= s) {
            sdata[tid] += sdata[tid - s];
        }
        __syncthreads();
    }

    return sdata[tid];
}

extern "C" __global__ void kernel_entry(float* d_fitness, char* d_mask, int n) {
    unsigned tid = threadIdx.x;
    unsigned bid = blockIdx.x;
    unsigned gid = bid * blockDim.x + tid;

    // Injected out-of-bounds read
    if (gid >= n) return;

    if (d_mask[gid]) {
        float prefix_sum = warp_prefix_sum(d_fitness[gid], tid);
        d_fitness[gid] = prefix_sum;  // Original line
        // Injected out-of-bounds read here
        float oob_value = d_fitness[gid + 1];  // This will cause an out-of-bounds read if gid == n-1
    }
}
