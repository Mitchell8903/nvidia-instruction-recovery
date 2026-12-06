// task: Vector max reduction (max(A[i])) int
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array, n - number of elements in A
// bounds: n > 0
// launch: grid size = ceil(n / blockDim.x), block size = any power of 2 <= warpSize (32)

__device__ int max_reduction(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int* A, int n, int* result) {
    extern __shared__ int sdata[];

    // load shared memory
    unsigned tid = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + tid;
    if (i < n) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = INT_MIN; // Ensure no out-of-bounds access
    }
    __syncthreads();

    // reduce within block
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_reduction(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // write result for this block to global memory
    if (tid == 0) {
        atomicMax(result, sdata[0]);
    }
}
