// task: Check for stationarity of residuals using Dickey-Fuller test components (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   residuals: float pointer to input residuals array, length N
// bounds: N > 0, residuals not modified by kernel
// launch: grid size (1), block size (N)
extern "C" __global__ void kernel_entry(float* residuals, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += residuals[i];
    }
    __syncthreads();

    float mean = sum / static_cast<float>(N);
    float diff_sum = 0.0f;
    if (threadIdx.x == 0) { // Introduce divergence
        for (int i = 0; i < N - 1; ++i) {
            diff_sum += (residuals[i + 1] - residuals[i]);
        }
    }
    __syncthreads();

    float variance = diff_sum / static_cast<float>(N - 1);
    __syncthreads();

    if (variance == 0.0f) {
        // Stationary condition met
        residuals[idx] = 1.0f;
    } else {
        // Non-stationary condition met
        residuals[idx] = 0.0f;
    }
}
