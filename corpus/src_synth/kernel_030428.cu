// task: PIC field interpolation to particle position (linear, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   field_data: input field data at grid points, [grid_width][grid_height]
// bounds: grid_width > 0, grid_height > 0, particle_positions: [num_particles][2], num_particles > 0
// launch: (num_particles + blockDim.x - 1) / blockDim.x

__device__ float interpolate(float x, float y, const float* field_data, int width, int height) {
    int xi = __float2int_rn(x);
    int yi = __float2int_rn(y);

    if (xi < 0 || xi >= width - 1 || yi < 0 || yi >= height - 1) return 0.0f;

    float dx = x - xi;
    float dy = y - yi;

    float v00 = field_data[yi * width + xi];
    float v10 = field_data[yi * width + (xi + 1)]; // OOB read here
    float v01 = field_data[(yi + 1) * width + xi];
    float v11 = field_data[(yi + 1) * width + (xi + 1)];

    return v00 * (1.0f - dx) * (1.0f - dy)
           + v10 * dx * (1.0f - dy)
           + v01 * (1.0f - dx) * dy
           + v11 * dx * dy;
}

extern "C" __global__ void kernel_entry(float* particle_values, const float* field_data, const float* particle_positions, int grid_width, int grid_height, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    float x = particle_positions[idx * 2];
    float y = particle_positions[idx * 2 + 1];

    particle_values[idx] = interpolate(x, y, field_data, grid_width, grid_height);
}
