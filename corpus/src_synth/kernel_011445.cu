// task: Exclusive prefix sum of 1D int array using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void exclusivePrefixSum(int* a, const int n) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = a[i];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // Perform the exclusive prefix sum in shared memory
    for (int s = 1; s <= blockDim.x / 2; s *= 2) {
        if (tid >= s && tid < n - s) {  // Injected divergence
            sdata[tid] += sdata[tid - s];
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (i < n) {
        a[i] = sdata[tid];
    }
}

extern "C" __global__ void kernel_entry(int* a, int n, int* output) {
    exclusivePrefixSum(a, n);
}
