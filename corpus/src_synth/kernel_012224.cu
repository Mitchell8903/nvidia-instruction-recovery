// task: Batched intersection of float arrays, using shared memory per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (input array 1), B (input array 2), C (output array), N (number of elements)
// bounds: A and B must be at least N elements long, C must be at least N/4 elements long
// launch: Grid stride loop, block size should be a multiple of 4

__device__ float intersect(float a, float b) {
    return fminf(a, b);
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    __shared__ float shared_A[16];
    __shared__ float shared_B[16];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int idx = bid * 4 + tid;

    if (idx < N / 4) {
        shared_A[tid] = A[idx * 4];
        shared_B[tid] = B[idx * 4];
        // Removed __syncthreads() here

        C[idx] = intersect(shared_A[tid], shared_B[tid]);
        __syncthreads();
    }
}
