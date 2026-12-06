// task: Deduplicate a sorted int array, removing all but one instance of each value.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    // Load shared memory
    extern __shared__ int s_data[];
    s_data[tid] = input[tid];
    if (tid < blockDim.x / 2) {  // Introduce barrier divergence
        __syncthreads();
    }

    // Write the first element to output
    if (tid == 0) {
        output[0] = s_data[0];
    }

    // Deduplicate in grid-stride loop
    for (int i = tid + blockDim.x; i < size; i += blockDim.x * gridDim.x) {
        if (s_data[i] != s_data[i - 1]) {
            output[tid + blockDim.x * gridDim.x + (i - tid)] = s_data[i];
        }
    }

    __syncthreads();

    // Write the last element to output
    if (tid == blockDim.x * gridDim.x - 1) {
        output[size - 1] = s_data[blockDim.x * gridDim.x - 1];
    }
}
