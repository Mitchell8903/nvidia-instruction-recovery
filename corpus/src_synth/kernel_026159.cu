// task: Evaluate log-likelihood for a spatial regression model (float, Conditional Auto-Regressive)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float safe_log(float x) {
    return x > 0 ? logf(x) : -1e38f;
}

extern "C" __global__ void kernel_entry(const float* X, const float* y, const float* theta, float* log_likelihood, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i <= N; ++i) { // Out-of-bounds read: change < to <=
        if (i != idx) {
            float diff = X[idx * N + i] - X[i * N + i];
            sum += safe_log(1.0f + theta[0] * diff);
        }
    }

    log_likelihood[idx] = -sum;
}
