// task: Batched computation of 3x3 matrix transpose-vector product (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - float pointer to input matrix, B - float pointer to input vector, C - float pointer to output vector
// bounds: A is NxN, B and C are 1xN, N > 0
// launch: gridDim.x = N, blockDim.x = 32

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int row = blockIdx.x;
    if (row >= N) return;

    int tid = threadIdx.x;
    float sum = 0.0f;

    for (int col = tid; col <= 32; col += blockDim.x) { // Shift index by +1
        sum += A[row * N + col] * B[col]; // Out-of-bounds write here
    }

    __syncthreads();

    if (tid == 0) {
        C[row] = sum;
    }
}
