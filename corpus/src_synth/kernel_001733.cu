// task: Cooperative group reduction sum across multiple blocks for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float reduce_group_sum(float val) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // Shared memory for storing partial sums from each thread
    __shared__ float sdata[32];

    sdata[tid] = val;
    __syncthreads();

    // Reduce within the block using a grid-stride loop
    for (unsigned int s = 16; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];  // Out-of-bounds read here, change to sdata[tid + s % 32]
        __syncthreads();
    }

    // Write the result for each block to shared memory
    if (tid == 0) {
        sdata[bid] = sdata[0];
    }
    __syncthreads();

    // Sum across blocks
    float block_sum = bid == 0 ? sdata[0] : 0;
    if (tid < blockDim.x / 32) {
        block_sum += sdata[tid * 32 + blockIdx.x % 32];
    }
    __syncthreads();

    // Reduce the block sums in the first block
    if (bid == 0) {
        for (unsigned int s = 16; s > 0; s >>= 1) {
            if (tid < s)
                sdata[tid] += sdata[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            sdata[0] += block_sum;
        }
    }
    __syncthreads();

    // Output the final sum
    return tid == 0 ? sdata[0] : 0;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float sum = reduce_group_sum(input[idx]);
        atomicAdd(output, sum);
    }
}
