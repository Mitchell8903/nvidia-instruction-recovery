// task: Perform element-wise multiplication of two arrays (C[i] = A[i] * B[i], float).
// injection_type: divergent_thread

// args:   A - input array 1, B - input array 2, C - output array
// bounds: A and B must be of the same size, C must have at least as many elements as A (or B)
// launch: Each thread calculates one element of C

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    C[idx] = A[idx] * B[idx];
}
