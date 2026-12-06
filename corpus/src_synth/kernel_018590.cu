// task: Warp-level prefix sum (float, inclusive)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float warp_prefix_sum(float value) {
    __shared__ float shared[32];

    unsigned int tid = threadIdx.x & 0x1f;
    shared[tid] = value;

    for (int stride = 1; stride < 32; stride *= 2) {
        if (tid >= stride) { // Move the sync to before the read
            shared[tid] += shared[tid - stride];
        }
        __syncthreads(); // Synchronize here
    }

    return shared[tid];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gidx = bid * blockDim.x + tid;

    if (gidx < n) {
        output[gidx] = warp_prefix_sum(input[gidx]);
    }
}
