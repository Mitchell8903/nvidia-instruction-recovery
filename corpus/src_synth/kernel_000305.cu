// task: Matrix row normalization (A[i,:] = A[i,:] / L2_norm(A[i,:])) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of floats, N - number of rows, M - number of columns
// bounds: 0 <= i < N, 0 <= j < M
// launch: (N + blockDim.x - 1) / blockDim.x, 1

__device__ float l2_norm(float* row, int length) {
    float sum = 0.0f;
    for (int j = 0; j < length; ++j) {
        sum += row[j] * row[j];
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* A, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float* row = &A[i * M];
    float norm = l2_norm(row, M);
    if (norm == 0.0f) return; // Avoid division by zero

    for (int j = 0; j < M; ++j) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        row[j] /= norm;
    }
}
