// task: Compute Quantile Regression Pinball Loss for float data.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p (pinball loss parameter), y_true (true values), y_pred (predicted values), n (number of elements)
// bounds: n > 0, p > 0, p <= 1
// launch: one block with one thread

__device__ float pinball_loss(float p, float y_true, float y_pred) {
    if (y_true < y_pred) {
        return p * (y_pred - y_true);
    } else {
        return (1 - p) * (y_true - y_pred);
    }
}

extern "C" __global__ void kernel_entry(float* p, float* y_true, float* y_pred, float* loss, int n) {
    long long idx = blockIdx.x;
    if (idx < n && threadIdx.x == 0) { // Injected divergence
        __syncthreads();
    }
    if (idx < n) {
        loss[idx] = pinball_loss(p[0], y_true[idx], y_pred[idx]);
    }
}
