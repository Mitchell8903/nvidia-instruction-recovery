// task: Generate stress testing scenarios (float, shift parameters for GBM)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input float array
//        shift_params - pointer to parameters for GBM simulation
// bounds: data has at least size threads * blocks
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* data, const float* shift_params) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Apply GBM simulation
    float delta_t = 1.0f / (gridDim.x * blockDim.x);
    data[idx] *= exp(shift_params[0] * delta_t - 0.5f * shift_params[1] * delta_t * delta_t);

    // Removed __syncthreads() here to introduce WAR race
}
