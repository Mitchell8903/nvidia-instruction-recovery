// task: Calculate the Jacobian matrix of flux vectors (float, 5x5 per cell)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_fluxes: input flux vectors, float pointer to [grid_size][5*5]
// bounds: grid_size >= 1
// launch: gridDim.x * blockDim.x >= grid_size

__device__ float calculate_jacobian(const float* in_fluxes, long long cell_idx) {
    float jacobian = 0.0f;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            jacobian += in_fluxes[cell_idx * 25 + i * 5 + j] * in_fluxes[cell_idx * 25 + i * 5 + j];
        }
    }
    return jacobian;
}

extern "C" __global__ void kernel_entry(float* out_jacobians, const float* in_fluxes, long long grid_size) {
    const int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx <= grid_size) {  // Change from < to <=
        float jacobian = calculate_jacobian(in_fluxes, cell_idx);
        out_jacobians[cell_idx] = jacobian;  // No change here
    }
}
