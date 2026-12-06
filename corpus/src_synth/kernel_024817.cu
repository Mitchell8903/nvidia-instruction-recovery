// task: Compute variance-covariance matrix of GLM coefficients (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input data matrix (float), N - number of rows, M - number of columns
// bounds: 0 <= i < N, 0 <= j < M
// launch: grid-stride loop over each element in X
extern "C" __global__ void kernel_entry(float* X, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N * M)) return;

    int row = idx / M;
    int col = idx % M;

    float mean_col = 0.0f;
    for (int i = 0; i < N; ++i) {
        mean_col += X[i * M + col];
    }
    mean_col /= static_cast<float>(N);

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        float diff = X[i * M + col] - mean_col;
        sum += diff * diff;
    }

    // Removed __syncthreads()

    if (idx == 0) {
        float variance = sum / static_cast<float>(N);
        atomicAdd(&X[row * M + col], variance);
    }
}
