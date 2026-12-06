// task: Infer LSTM layer for demand forecast (half, batched GEMM, Tensor Cores).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data [pointer to float], weights [pointer to float], biases [pointer to float], output_data [pointer to float]
// bounds: input_size > 0, batch_size > 0, hidden_size > 0
// launch: gridDim.x * blockDim.x == batch_size, gridDim.y * blockDim.y == hidden_size

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ void gemm_half(float* A, float* B, float* C, int M, int K, int N) {
    __shared__ float As[16][16], Bs[16][16];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < K; k += 16) {
        if (row < M && k + threadIdx.x < K) As[threadIdx.y][threadIdx.x] = A[row * K + k + threadIdx.x];
        else As[threadIdx.y][threadIdx.x] = 0.0f;
        if (col < N && k + threadIdx.y < K) Bs[threadIdx.x][threadIdx.y] = B[(k + threadIdx.y) * N + col];
        else Bs[threadIdx.x][threadIdx.y] = 0.0f;
        __syncthreads();
        for (int m = 0; m < 16; ++m) sum += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = sum;
}

extern "C" __global__ void kernel_entry(float* input_data, float* weights, float* biases, float* output_data, int input_size, int batch_size, int hidden_size) {
    int tid = blockIdx.y * blockDim.y + threadIdx.y;
    if (tid >= hidden_size) return;

    __shared__ float state[16];
    for (int i = 0; i < 16; ++i) state[i] = 0.0f;
    __syncthreads();

    gemm_half(input_data + blockIdx.x * input_size, weights + tid * input_size, state, hidden_size, input_size, 1);

    float cell = state[tid];
    for (int i = 0; i < 16; ++i) {
        if (blockIdx.x * batch_size + i < batch_size) output_data[(blockIdx.x * batch_size + i) * hidden_size + tid] = sigmoid(cell);
    }
}
