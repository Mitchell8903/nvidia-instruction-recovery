// task: Compute weights for IRLS based on residuals from previous iteration (Bisquare loss, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   residuals - input array of residuals (float)
// bounds: residuals array has size N, where N > 0
// launch: kernel should be launched with grid stride loop over residuals

extern "C" __global__ void kernel_entry(float* residuals, float* weights, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float residual = residuals[idx];
    float weight = 0.0f;

    if (residual != 0.0f) {
        float abs_res = fabs(residual);
        if (abs_res <= 1.0f) {
            weight = 1.0f - abs_res * abs_res;
        }
    }

    // Remove the synchronization barrier
    // __syncthreads();

    weights[idx] = weight;
}
