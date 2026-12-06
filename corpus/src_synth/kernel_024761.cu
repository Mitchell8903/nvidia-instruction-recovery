// task: Compute gradients for multiple output regression (∂MSE/∂W_jk) for double.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   Y_pred - predicted outputs [N], Y_true - true outputs [N], W - weights [K][M], dW - gradients [K][M]
// bounds: N > 0, M > 0, K > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(const double* Y_pred, const double* Y_true, const double* W, double* dW, int N, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads(); // Barrier divergence
    }
    if (idx < N) {
        for (int k = 0; k < K; ++k) {
            double error = Y_pred[idx] - Y_true[idx];
            for (int m = 0; m < M; ++m) {
                dW[k * M + m] += error * W[k * M + m];
            }
        }
    }
}
