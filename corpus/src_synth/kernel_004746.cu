// task: Sort `int` array using a comparison network optimized for SIMD
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: pointer to input/output array of integers
// bounds: size must be a power of 2 and at least 2
// launch: gridDim.x * blockDim.x must equal or exceed size

extern "C" __global__ void kernel_entry(int* A, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x << bid;

    // Load data into shared memory
    __shared__ int sA[32];
    if (tid < size) {
        sA[tid] = A[tid];
    }
    __syncthreads();

    // Bubble sort within warp using comparison network
    for (int i = stride / 2; i > 0; i >>= 1) {
        int j = tid ^ i;
        if (j < size && sA[j] < sA[tid]) {
            sA[tid] = sA[j]; // Plain non-atomic write instead of atomicExch
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    if (tid < size) {
        A[tid] = sA[tid];
    }
}
