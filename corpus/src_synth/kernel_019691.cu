// task: Element-wise matrix addition (float, 3x3).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix 1, B - input matrix 2, C - output matrix, N - dimension of the matrix
// bounds: N must be at least 1
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y == 1
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(N)) { // One out-of-bounds read vulnerability here
        C[idx] = A[idx] + B[idx];
    }
}
