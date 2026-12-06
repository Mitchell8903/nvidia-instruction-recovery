// task: Batched outer product (C_b = A_b * B_b^T, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of size (N, M), B: input matrix of size (M, P), C: output matrix of size (N, P)
// bounds: N > 0, M > 0, P > 0
// launch: gridDim.x * blockDim.x >= N, gridDim.y * blockDim.y >= M, gridDim.z * blockDim.z >= P

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N, int M, int P) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    long long col = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= P) return;

    float sum = 0.0f;
    for (int k = 0; k < M; ++k) {
        float a = A[row * M + k];
        float b = B[k * P + col]; // Missing __syncthreads()
        sum += a * b;
    }

    C[row * P + col] = sum;
}
