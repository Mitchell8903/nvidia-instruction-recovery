// task: Fused matrix-vector multiplication with element-wise Hard Tanh (float32).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input matrix, x: input vector, y: output vector, m: rows in A, n: columns in A
// bounds: 0 <= i < m, 0 <= j < n
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n

__device__ float hard_tanh(float x) {
    return fminf(fmaxf(x, -1.0f), 1.0f);
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, float* y, int m, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += A[row * n + i] * x[i];
        }
        y[row * n + col] = hard_tanh(sum);
    }
}
