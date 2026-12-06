// task: Create run-level pairs for 8x8 block of int16 coefficients (variable length output)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input coefficients, B - output pairs, N - number of elements
// bounds: A and B are at least N/2 elements long, N is a multiple of 8
// launch: gridDim.x * blockDim.x == N / 2

__device__ __forceinline__ int16_t min(int16_t a, int16_t b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ int16_t max(int16_t a, int16_t b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int16_t* A, int16_t* B, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    __shared__ int16_t s_A[8];

    // Out-of-bounds read here: s_A[tid + 4] instead of s_A[tid + 3]
    s_A[tid] = A[bid * 16 + tid];
    __syncthreads();

    if (tid < 4) {
        B[bid * 8 + tid] = max(s_A[tid], s_A[tid + 4]); // Out-of-bounds read here
    }
    __syncthreads();

    if (tid == 0) {
        B[bid * 4] = max(B[bid * 4], B[bid * 4 + 1]);
        B[bid * 2] = max(B[bid * 2], B[bid * 2 + 1]);
    }
    __syncthreads();

    if (tid == 0) {
        B[bid] = max(B[bid], B[bid + 1]);
    }
}
