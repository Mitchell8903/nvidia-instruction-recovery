// task: Compute pseudo-inverse using Cholesky decomposition of X^T X (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* __restrict__ X, const int M, const int N, float* __restrict__ invX) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    const int row = idx / N;
    const int col = idx % N;

    // Compute X^T X
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        const float x = X[row * N + k];
        const float y = X[col * N + k];
        sum += x * y;
    }

    // Store result in invX
    invX[idx] = sum;
}
