// task: Fully connected layer (GEMM + Bias) + GELU activation, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix (m x k), B: weight matrix (k x n), C: output matrix (m x n), bias: bias vector (1 x n)
// bounds: m, n, k are positive integers; A[m][k], B[k][n], C[m][n], bias[n]
// launch: Grid(m/nthreads, n/nthreads); Block(nthreads, 1)

__device__ float gelu(float x) {
    return 0.5f * (x + tanh(0.7978845608 * (x + 0.044715 * x * x * x * x)));
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, const float* bias, int m, int n, int k) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x * blockDim.x + tid;
    if (row >= m) return;

    __shared__ float s_B[64]; // Shared memory for weights
    if (tid < k) {
        s_B[tid] = B[blockIdx.y * blockDim.x + tid];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i <= k; ++i) { // Out-of-bounds write here
        sum += A[row * k + i] * s_B[i];
    }

    if (tid == 0) {
        C[row * n + blockIdx.y] = gelu(sum + bias[blockIdx.y]);
    }
}
