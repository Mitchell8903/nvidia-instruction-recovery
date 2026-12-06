// task: Cardinality of a sorted double array, counting unique elements with strict comparison.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, int* output, const int n) {
    extern __shared__ double shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared[tid] = input[i];
    } else {
        shared[tid] = 0.0; // Padding for boundary conditions
    }
    __syncthreads();

    // Perform reduction to count unique elements
    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (tid < stride) {
            if (shared[tid] != shared[tid + stride]) {
                shared[tid] = 1.0; // Mark as unique
            } else {
                shared[tid] = 0.0; // Mark as duplicate
            }
        }
        stride >>= 1;
    }

    // Swap the order of read and write that cause WAR race
    if (tid < stride) {
        __syncthreads(); // Remove this barrier
    }

    // Write result to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared[0] != 0.0;
    }
}
