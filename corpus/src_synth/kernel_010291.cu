// task: BSM Gamma using finite differences on underlying price (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_underlying, float* d_gamma, int* d_bounds) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_bounds[0]) return;

    float underlying = d_underlying[idx];
    float gamma = 0.0f;

    // Ensure bounds for finite difference calculations
    if (idx > 0 && idx < d_bounds[0] - 1) {
        gamma = (d_underlying[idx + 1] - 2 * d_underlying[idx] + d_underlying[idx - 1]) / ((d_underlying[idx + 1] - d_underlying[idx]) * (d_underlying[idx] - d_underlying[idx - 1]));
    } else if (idx == 0) {
        gamma = (d_underlying[idx + 1] - d_underlying[idx]) / ((d_underlying[idx + 1] - d_underlying[idx]) * (d_underlying[idx + 2] - d_underlying[idx + 1]));
    } else if (idx == d_bounds[0] - 1) {
        gamma = (d_underlying[idx] - d_underlying[idx - 1]) / ((d_underlying[idx + 1] - d_underlying[idx]) * (d_underlying[idx] - d_underlying[idx - 2]));
    }

    d_gamma[idx] = gamma;
}
