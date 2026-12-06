// task: GEMM (float) C=A*B, using shared memory and vectorized loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix (shared), B - input matrix (global), C - output matrix (global)
// bounds: A is MxK, B is KxN, C is MxN
// launch: gridDim.x = ceil(M/16), blockDim.x = 16; gridDim.y = ceil(K/16), blockDim.y = 16
extern "C" __global__ void kernel_entry(float* A_shared, float* B_global, float* C, int M, int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; k += blockDim.x) {
        __shared__ float A_tile[16][16];
        A_tile[threadIdx.y][threadIdx.x] = A_shared[row * K + (k + threadIdx.x)];
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        float B_val = B_global[(k + threadIdx.x) * N + col];
        sum += A_tile[threadIdx.y][threadIdx.x] * B_val;
    }

    C[row * N + col] = sum;
}
