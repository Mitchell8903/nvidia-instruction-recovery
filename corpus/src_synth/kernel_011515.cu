// task: Bitwise OR reduction of 1D `unsigned int` array
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_array - Pointer to the input array of unsigned integers
// bounds: 0 <= idx < gridDim.x * blockDim.x, where idx is the linear thread index
// launch: gridDim.x * blockDim.x >= array_size

__device__ unsigned int reduce_block(unsigned int* shared_mem, unsigned int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_mem[tid] |= shared_mem[tid + s];
        }
        __syncthreads();
    }
    return shared_mem[0];
}

extern "C" __global__ void kernel_entry(unsigned int* input_array, unsigned int* output_array, int array_size) {
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ unsigned int s_data[];
    if (idx < array_size) {
        s_data[tid] = input_array[idx];
    } else {
        s_data[tid] = 0; // Initialize with zero if out of bounds
    }
    __syncthreads();

    // Perform reduction in shared memory
    unsigned int result = reduce_block(s_data, tid);

    // Write the result to global memory
    if (tid == 0) {
        output_array[blockIdx.x] = result;
    }
}
