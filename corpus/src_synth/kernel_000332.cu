// task: Cholesky decomposition: compute square root of diagonal element (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix in row-major order
// bounds: A is a square matrix of size N x N, N > 0
// launch: 1D grid with at least N threads

extern "C" __global__ void kernel_entry(float* A, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int j = 0; j < idx; ++j) {
        sum += A[idx * N + j] * A[idx * N + j];
    }
    // Remove the synchronization barrier
    A[idx * N + idx] -= sum;
    if (A[idx * N + idx] < 0.0f) {
        A[idx * N + idx] = 0.0f; // Clamp to zero for numerical stability
    } else {
        A[idx * N + idx] = sqrtf(A[idx * N + idx]);
    }
}
