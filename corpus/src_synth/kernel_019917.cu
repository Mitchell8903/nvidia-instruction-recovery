// task: Multiply matrix by constant vector row-wise (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, const int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    for (int col = 0; col <= N; ++col) { // Injection: change '<' to '<='
        A[row * N + col] *= B[col];
    }
}
