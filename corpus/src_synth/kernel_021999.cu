// task: Perform a block-level population sorting by a secondary objective.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of integers, B - output array of integers, n - size of arrays
// bounds: n is positive and within grid/block size limits
// launch: grid-stride loop over n elements

extern "C" __global__ void kernel_entry(int* A, int* B, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Shared memory for block sorting
    __shared__ int sA[256];

    // Load data into shared memory
    if (tid < n) {
        sA[tid] = A[tid];
    }
    __syncthreads();

    // Block-level population sort by value
    for (int stride = 1; stride <= bdim / 2; stride *= 2) {
        __syncthreads();
        if (tid + stride < bdim && sA[tid] > sA[tid + stride]) { // Vulnerability: oob read
            int temp = sA[tid];
            sA[tid] = sA[tid + stride];
            sA[tid + stride] = temp;
        }
    }

    // Write sorted data back to global memory
    if (tid < n) {
        B[tid] = sA[tid];
    }
}
