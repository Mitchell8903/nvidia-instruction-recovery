// task: Fused calculation of y_pred, residuals and MSE for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pred (float pointer), target (float pointer), n (int)
// bounds: n > 0
// launch: grid-stride loop with block size <= n

extern "C" __global__ void kernel_entry(float* pred, float* target, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float y_pred = pred[idx];
    float residual = y_pred - target[idx];
    float mse = residual * residual;

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Store the results back to global memory
    pred[idx] = y_pred;  // Reuse the output buffer for residuals
    target[idx] = mse;
}
