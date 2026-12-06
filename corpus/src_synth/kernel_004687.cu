// task: Sort `int` array using `__shfl_xor_sync` for bitonic compare-exchange operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input int array, n - number of elements
// bounds: n is a power of 2
// launch: grid-stride loop with block size 64

__device__ void bitonicCompareExchange(int* a, int stride) {
    int val = a[threadIdx.x];
    a[threadIdx.x] = __shfl_xor_sync(0xFFFFFFFF, val, stride);
}

extern "C" __global__ void kernel_entry(int* a, int n) {
    __shared__ int shared[64];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory
    shared[threadIdx.x] = a[idx];
    // Removed __syncthreads() here

    // Bitonic sort using shuffle operations
    for (int s = 1; s < blockDim.x; s <<= 1) {
        bitonicCompareExchange(shared, s);
        __syncthreads();
    }

    // Write back sorted data to global memory
    a[idx] = shared[threadIdx.x];
}
