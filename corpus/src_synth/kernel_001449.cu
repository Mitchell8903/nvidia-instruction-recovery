// task: Fused matrix-vector multiplication for LSTM forget gate with `__ldg` for b_f (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, x - vector, b_f - bias vector, y - output vector
// bounds: A is m x n, x is 1 x n, b_f is 1 x m, y is 1 x m
// launch: (m / 256 + 1) * block_size_x, block_size_x

__device__ float sigmoid(float x) {
    return __expf(x) / (1.0f + __expf(-x));
}

extern "C" __global__ void kernel_entry(const float* A, const float* x, const float* b_f, float* y, int m, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;

    float sum = 0.0f;
    for (int col = 0; col < n; ++col) {
        float val = __ldg(A + row * n + col);
        sum += val * __ldg(x + col);
    }
    sum += __ldg(b_f + row);

    y[row + 1] = sigmoid(sum); // Out-of-bounds write: y[row + 1]
}
