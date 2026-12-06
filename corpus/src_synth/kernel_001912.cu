// task: Cooperative group all-gather across blocks for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    // args:   input - Input array of floats (device), output - Output array of floats (device), size - Size of the arrays (int)
    // bounds: size > 0
    // launch: cooperative groups, grid-stride loop

    __shared__ float shared[32]; // Shared memory to hold elements within a block
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // Load input data into shared memory
    if (tid < size) {
        shared[tid] = input[bid * blockDim.x + tid];
    }
    __syncthreads();

    // All-gather operation using cooperative groups
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s]; // Removed atomicAdd, replaced with plain write
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        output[bid] = shared[0];
    }
}
