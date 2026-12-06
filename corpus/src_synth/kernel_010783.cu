// task: Sort payoffs (double, block-wise radix sort for VaR)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_payoffs - input and output array of payoffs (double)
// bounds: d_payoffs has at least 256 elements per block
// launch: each block should have exactly 256 threads

__device__ void radix_sort_step(double* arr, int bit) {
    __shared__ double shared[256];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    shared[tid] = arr[i];
    if (tid == 0) { __syncthreads(); }  // Divergent barrier

    // Sort by radix
    for (int s = 1; s <= 8; s <<= 3) {
        int mask = ((1 << s) - 1) << bit;
        double a = shared[tid & ~mask], b = shared[tid & mask];
        if ((tid & mask) == 0) {
            arr[i] = b;
        } else {
            arr[i] = a;
        }
    }
}

extern "C" __global__ void kernel_entry(double* d_payoffs, int num_payoffs) {
    __shared__ double shared[256];
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < num_payoffs) {
        shared[tid] = d_payoffs[i];
        if (tid == 0) { __syncthreads(); }  // Divergent barrier

        for (int bit = 0; bit < 64; bit += 8) {
            radix_sort_step(shared, bit);
        }

        d_payoffs[i] = shared[tid];
    }
}
