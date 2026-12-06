// task: Determine sea ice thickness distribution for `float` categories using advection-diffusion.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n: number of grid points, dt: time step, diff_coeff: diffusion coefficient, advect_coeff: advection coefficient, sea_ice: input sea ice thickness, output: output sea ice thickness
// bounds: 0 <= i < n for all indices
// launch: gridDim.x * blockDim.x >= n

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(int n, float dt, float diff_coeff, float advect_coeff, const float* sea_ice, float* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    float laplacian = 0.0f;
    if (i > 0 && i < n - 1) {
        laplacian = diff_coeff * (sea_ice[i + 1] - 2 * sea_ice[i] + sea_ice[i - 1]);
    } else if (i == 0) {
        laplacian = diff_coeff * (sea_ice[1] - 2 * sea_ice[0] + sea_ice[n - 1]);
    } else if (i == n - 1) {
        laplacian = diff_coeff * (sea_ice[0] - 2 * sea_ice[n - 1] + sea_ice[n - 2]);
    }

    float advection = advect_coeff * (sea_ice[i] - sea_ice[(i + n - 1) % n]);

    // Inject WAW data race by replacing atomicAdd with a plain non-atomic write
    output[i] = clamp(sea_ice[i] + dt * (laplacian + advection), 0.0f, 1.0f);
}
