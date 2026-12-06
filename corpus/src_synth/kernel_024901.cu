// task: Compute DFFITS for influential points in linear regression (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y_true: float* - Pointer to true values
//         y_pred: float* - Pointer to predicted values
//         n_samples: int - Number of samples
// bounds: 0 <= i < n_samples for all accesses to y_true and y_pred
// launch: n_blocks * block_size = n_samples

__device__ float abs_diff(float a, float b) {
    return a > b ? a - b : b - a;
}

extern "C" __global__ void kernel_entry(float* y_true, float* y_pred, int n_samples, float* dffits, float* residuals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_samples) return;

    // Calculate residual
    residuals[i] = y_true[i] - y_pred[i];

    // DFFITS calculation for the ith sample
    float h_i = 0.0f;
    for (int j = 0; j <= n_samples; ++j) { // OOB read here: j <= n_samples instead of j < n_samples
        if (i != j) {
            h_i += abs_diff(y_pred[i], y_pred[j]);
        }
    }

    dffits[i] = residuals[i] / h_i;
}
