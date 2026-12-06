// task: Perform a block-level histogram of float gene values.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  Input array of gene values (float)
// bounds: input size is a power of two and fits in shared memory, grid size is 1x1x1 with block size equal to input size
// launch: kernel must be launched with exactly one block containing the number of elements in the input array

__device__ __forceinline__ int getIndex(int idx) {
    return (idx & (blockDim.x - 1));
}

extern "C" __global__ void kernel_entry(float* input, unsigned int* histogram, unsigned int num_elements) {
    __shared__ float shared_input[256];

    // Load data into shared memory
    int global_idx = threadIdx.x;
    if (global_idx < num_elements) {
        shared_input[threadIdx.x] = input[global_idx];
    }
    __syncthreads();

    // Initialize histogram bin for this thread
    unsigned int bin = 0;
    while (bin * blockDim.x + threadIdx.x < num_elements) {
        float value = shared_input[threadIdx.x + bin * blockDim.x];
        if (value >= -1.5f && value <= 1.5f) {
            int index = getIndex(value);
            atomicAdd(&histogram[index], 1); // Out-of-bounds write: 'index' can be equal to blockDim.x
        }
        __syncthreads();
        ++bin;
    }
}
