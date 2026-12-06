// task: GEMM (float) with fused Sigmoid activation (C=Sigmoid(alpha*A*B+beta*C))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   alpha - float multiplier for AB, beta - float multiplier for C, A - float*, B - float*, C - float*, D - float*
// bounds: A and B have dimensions m x k and k x n respectively. C has dimensions m x n. D is output with the same dimensions as C.
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n
extern "C" __global__ void kernel_entry(const float alpha, const float beta, const float* A, const float* B, const float* C, float* D) {
    int m = gridDim.x * blockDim.x;
    int n = gridDim.y * blockDim.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < m && idy < n) {
        float sum = 0.0f;
        for (int k = 0; k < blockDim.x; ++k) {
            int A_idx = idx + k * m;
            int B_idx = k * n + idy;
            sum += alpha * A[A_idx] * B[B_idx];
        }
        // Removed __syncthreads() here
        D[idx * n + idy] = (1.0f / (1.0f + expf(-sum - beta * C[idx * n + idy])));
    }
}
