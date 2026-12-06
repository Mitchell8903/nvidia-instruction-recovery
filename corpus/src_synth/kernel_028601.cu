// task: Element-wise addition of two float embedding vectors (C[i] = A[i] + B[i])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input vector 1, B - input vector 2, C - output vector, N - number of elements
// bounds: N > 0, A, B, and C are valid pointers to at least N floats
// launch: grid size (N + blockDim.x - 1) / blockDim.x, block size (32, 1, 1)
extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // One out-of-bounds read vulnerability
        C[idx] = A[idx] + B[idx];
    }
}
