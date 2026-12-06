// task: Transposed GEMM (C=A^T*B, half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix of size m x k, B: input matrix of size n x k, C: output matrix of size n x m
// bounds: m > 0, n > 0, k > 0
// launch: gridDim.x * blockDim.x = m, gridDim.y * blockDim.y = n
extern "C" __global__ void kernel_entry(char* A, char* B, char* C, int m, int n, int k) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long row = tid / blockDim.x;
    const long long col = tid % blockDim.x;

    __shared__ char shared_A[256];
    __shared__ char shared_B[256];

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const long long a_idx = (long long)i * m + row;
            const long long b_idx = (long long)i * n + col;
            shared_A[threadIdx.x] = A[a_idx];
            shared_B[threadIdx.y] = B[b_idx];

            // Removed __syncthreads()

            sum += static_cast<float>(shared_A[threadIdx.x]) * static_cast<float>(shared_B[threadIdx.y]);

            __syncthreads();
        }
        C[row * n + col] = static_cast<char>(sum);
    }
}
