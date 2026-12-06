// task: Batched element-wise addition (C = A + B) for float32 with shared memory caching.
// injection_type: divergent_thread

// args:   A - input array 1, B - input array 2, C - output array, N - number of elements in each array
// bounds: A, B, C must be aligned to the block size and have enough space for at least N elements
// launch: (blockSize, 1, 1), (numBlocks, 1, 1)

#include <cuda_runtime.h>

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    extern __shared__ float s_A[];
    extern __shared__ float s_B[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < N) {
        s_A[tid] = A[gid];
        s_B[tid] = B[gid];
    }
    __syncthreads(); // Divergent barrier introduced here

    if (gid < N) {
        C[gid] = add(s_A[tid], s_B[tid]);
    }
}
