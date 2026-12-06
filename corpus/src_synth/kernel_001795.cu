// task: Block-level all-reduce sum for float32
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input array of floats, output: reduced sum
// bounds: data_in size must be power of 2 and block size must divide it
// launch: grid_size = ceil(data_in_size / (block_size * 2)), block_size must be power of 2

__device__ float reduce_block(float* data) {
    int tid = threadIdx.x;
    __shared__ float shared[32];

    // Load data into shared memory
    if (tid < blockDim.x) {
        shared[tid] = data[tid];
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* data_in, float* output) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int index = tid + bid * (blockDim.x * 2);

    // Ensure bounds
    if (index >= blockDim.x * gridDim.x) {
        return;
    }

    // Perform reduction at the block level
    float sum = reduce_block(data_in + index);

    // Write result to global memory
    if (tid == 0) {
        output[bid] = sum;
    }
}
