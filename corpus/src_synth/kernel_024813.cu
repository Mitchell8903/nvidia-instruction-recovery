// task: Compute score function (gradient) for GLMs (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x [input features], y [ground truth labels], w [model weights], g [output gradients]
// bounds: 0 <= i < N, 0 <= j < M
// launch: N threads per block, M blocks

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(const float* x, const float* y, const float* w, float* g, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float pred = 0.0f;
    for (int j = 0; j < M; ++j) {
        pred += x[i * M + j] * w[j];
    }

    pred = sigmoid(pred);
    float error = pred - y[i];

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    for (int j = 0; j < M; ++j) {
        g[i * M + j] = error * x[i * M + j];
    }
}
