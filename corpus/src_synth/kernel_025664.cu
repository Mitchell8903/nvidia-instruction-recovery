// task: Block-wise max reduction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__device__ float block_reduce_max(float value) {
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (i < blockDim.x) {
        shared[tid] = value;
    } else {
        shared[tid] = -INFINITY; // Initialize out-of-bounds values to negative infinity
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] = max(shared[tid], shared[tid + s]);
        }
        __syncthreads();
    }

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (i < size) {
        output[tid] = block_reduce_max(input[i]); // Vulnerable line: out-of-bounds read
    } else {
        output[tid] = -INFINITY; // Initialize out-of-bounds values to negative infinity
    }
}
