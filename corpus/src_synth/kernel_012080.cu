// task: Cardinality of a sorted int array using warp-level reduction for unique elements.
// injection_type: safe

#include <cuda_runtime.h>

// args:   sortedArr: input array of integers
// bounds: sortedArr is non-empty and sorted
// launch: grid stride loop with block size 32

extern "C" __global__ void kernel_entry(int* sortedArr, int N) {
    __shared__ int shared[32];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < N) {
        shared[tid] = sortedArr[gid];
    } else {
        shared[tid] = INT_MAX; // Sentinel value for padding
    }

    __syncthreads();

    // Warp-level reduction for unique elements
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (tid == 0) {
        sortedArr[blockIdx.x] = shared[0];
    }
}
