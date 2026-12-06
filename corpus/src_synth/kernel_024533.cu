// task: Compute Ridge regression gradient (∂MSE/∂w_j + λ*w_j) for float data.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float ridge_loss_gradient(float X_i_j, float y_i, float w_j, float lambda) {
    return (X_i_j * (y_i - w_j * X_i_j)) + (lambda * w_j);
}

extern "C" __global__ void kernel_entry(const float* X, const float* y, const float* w, float* grad, float lambda, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < M) {
        float sum = 0.0f;
        for (int k = 0; k <= M; ++k) { // Change 'M' to 'M+1'
            sum += ridge_loss_gradient(X[i * M + k], y[i], w[k], lambda);
        }
        grad[j] = sum;
    }
}
