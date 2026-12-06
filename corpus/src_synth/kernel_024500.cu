// task: Compute Mean Squared Error (MSE) from residuals for float data.
// injection_type: safe

#include <cuda_runtime.h>

// args:   residuals - input array of residuals (float)
// bounds: 0 <= index < num_residuals
// launch: grid size and block size can vary but num_residuals must be positive
extern "C" __global__ void kernel_entry(float* residuals, float* mse_result, int num_residuals) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= static_cast<long long>(num_residuals)) return;

    float local_mse = 0.0f;
    for (int i = 0; i < num_residuals; ++i) {
        float residual = residuals[i];
        local_mse += residual * residual;
    }
    mse_result[0] = local_mse / static_cast<float>(num_residuals);
}
