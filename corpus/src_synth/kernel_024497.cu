// task: Calculate residuals (y_true - y_pred) for float data.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calc_residual(float y_true, float y_pred) {
    return y_true - y_pred;
}

extern "C" __global__ void kernel_entry(
    const float* y_true,
    const float* y_pred,
    float* residuals,
    int n_samples
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n_samples) {
        residuals[idx] = calc_residual(y_true[idx], y_pred[idx]);
    }
}
