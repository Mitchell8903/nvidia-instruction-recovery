// task: Compute outer product of two vectors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i <= size; ++i) { // Change '<' to '<='
        sum += a[i] * b[i]; // Shift index by +1
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N) {
        C[row] = dotProduct(&A[row * N], &B[0], N);
    }
}
