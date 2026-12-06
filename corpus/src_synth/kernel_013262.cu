// task: Generate a regular 2D grid of values from irregular 2D samples using RBF interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x_samples, y_samples, z_samples - arrays of sample points and their corresponding values
// bounds: grids are large enough to hold all samples; grid size known at compile time
// launch: 1D block and grid sizes must match the number of output points

extern "C" __global__ void kernel_entry(float* x_samples, float* y_samples, float* z_samples,
                                       float* output_grid, int num_samples, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size) return;

    float x = static_cast<float>(idx % grid_size);
    float y = static_cast<float>(idx / grid_size);

    float interpolated_value = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        float dx = x - x_samples[i];
        float dy = y - y_samples[i];
        float dist_squared = dx * dx + dy * dy;

        if (dist_squared == 0.0f) {
            interpolated_value = z_samples[i];
            break;
        }

        float weight = exp(-dist_squared);
        interpolated_value += weight * z_samples[i];
    }

    output_grid[idx] = interpolated_value; // WAW data race here
}
