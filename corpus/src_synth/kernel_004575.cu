// task: Sort `int` array using a single-pass merge sort (if already mostly sorted)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input: input array, d_output: output array, size: number of elements
// bounds: size is a power of 2
// launch: grid size = block size = size / 2

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, int size) {
    __shared__ int shared[1024];

    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < size) {
        shared[threadIdx.x] = d_input[idx];
    }
    // Removed __syncthreads()

    // Merge sort single pass
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int i = threadIdx.x - stride;
        if (i >= 0 && idx - stride >= 0) {
            if (shared[i] > shared[idx]) {
                __syncwarp();
                shared[idx] = shared[i];
                shared[i] = d_input[idx]; // Race condition here
            }
        }
    }

    __syncthreads(); // Added __syncthreads() here

    if (idx < size) {
        d_output[idx] = shared[threadIdx.x];
    }
}
