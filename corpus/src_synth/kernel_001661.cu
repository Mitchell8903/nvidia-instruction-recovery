// task: Backward pass for Softmax * V matrix multiplication (gradient for V) for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float softmax(float* logits, int index, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += exp(logits[i]);
    }
    return exp(logits[index]) / sum;
}

extern "C" __global__ void kernel_entry(float* logits, float* V, float* dV, int N, int M) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= M) return;

    float logit = logits[row * M + col];
    float prob = softmax(logits, row * M + col, M);

    for (int i = 0; i < M; ++i) {
        dV[row * M + i] = V[row * M + i] - prob;
    }
}
