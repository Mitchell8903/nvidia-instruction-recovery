// task: Compute Gamma using finite differences (float, perturb underlying, MC pricing)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int N, float dt, float* gamma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perturb the underlying
    float perturbed_data = data[idx] + 0.1f * dt; // Example perturbation

    // Compute Gamma using finite differences
    float gamma_value;
    if (idx == 0) {
        gamma_value = (data[1] - data[0]) / dt;
    } else if (idx == N - 1) {
        gamma_value = (data[N - 1] - data[N - 2]) / dt;
    } else {
        gamma_value = (data[idx + 1] - data[idx - 1]) / (2 * dt);
    }

    // Store the result
    __syncthreads(); // Add missing synchronization barrier here
    gamma[idx] = gamma_value;
}
