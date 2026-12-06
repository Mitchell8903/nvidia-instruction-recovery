// task: Apply 3D explicit diffusion using a 13-point stencil for anisotropic effects (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float anisotropic_diffusion(float center, float neighbor, float diff_coeff, float dx, float dy, float dz) {
    return diff_coeff * ((center - neighbor) / (dx * dx));
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float diffusion_coefficient, float dx, float dy, float dz, int grid_size_x, int grid_size_y, int grid_size_z) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long z = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (x < 0 || x >= grid_size_x) return;
    if (y < 0 || y >= grid_size_y) return;
    if (z < 0 || z >= grid_size_z) return;

    float sum = input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x];

    // Stencil weights
    float w1 = anisotropic_diffusion(input_data[(z-1) * grid_size_y * grid_size_x + y * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);
    float e1 = anisotropic_diffusion(input_data[(z+1) * grid_size_y * grid_size_x + y * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);
    float n1 = anisotropic_diffusion(input_data[z * grid_size_y * grid_size_x + (y-1) * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);
    float s1 = anisotropic_diffusion(input_data[z * grid_size_y * grid_size_x + (y+1) * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);
    float b1 = anisotropic_diffusion(input_data[(z-2) * grid_size_y * grid_size_x + y * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);
    float t1 = anisotropic_diffusion(input_data[(z+2) * grid_size_y * grid_size_x + y * grid_size_x + x], input_data[z * grid_size_y * grid_size_x + y * grid_size_x + x], diffusion_coefficient, dx, dy, dz);

    sum += (w1 - e1 + n1 - s1 + b1 - t1) / 6.0f;

    // Inject WAW data race
    output_data[z * grid_size_y * grid_size_x + y * grid_size_x + x] = sum; // Removed atomicAdd and if condition
}
