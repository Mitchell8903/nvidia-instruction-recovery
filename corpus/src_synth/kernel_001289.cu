// task: Batched GEMV with shared memory tiling for W_xh * x_t for RNN hidden state (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float matmul(float* A, float* B, int M, int K, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < K; k += 16) {
        if (row < M && k + threadIdx.x < K) {
            As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f;
        }
        if (col < N && k + threadIdx.y < K) {
            Bs[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + col];
        } else {
            Bs[threadIdx.x][threadIdx.y] = 0.0f;
        }

        for (int m = 0; m < 16; ++m) {
            sum += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }
    }

    if (row < M && col < N) {
        A[row * N + col] = sum;
    }
}

extern "C" __global__ void kernel_entry(float* W_xh, float* x_t, float* y_h, int batch_size, int hidden_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < batch_size && col < hidden_size) {
        matmul(W_xh + row * hidden_size, x_t + col * hidden_size, 1, hidden_size, 1);
    }
}
