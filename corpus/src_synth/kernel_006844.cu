// task: Deposit SPH momentum density to a grid (float3, linear interpolation).
// injection_type: war_data_race

#include <cuda_runtime.h>

struct Point {
    float x, y, z;
};

extern "C" __global__ void kernel_entry(
    const Point* particles, float* densities, int* indices, float* weights,
    int num_particles, int grid_size, float spacing)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const Point& p = particles[idx];
    int i = static_cast<int>((p.x - 0.5f * spacing) / spacing);
    int j = static_cast<int>((p.y - 0.5f * spacing) / spacing);
    int k = static_cast<int>((p.z - 0.5f * spacing) / spacing);

    if (i < 0 || i >= grid_size || j < 0 || j >= grid_size || k < 0 || k >= grid_size) return;

    float fx = (p.x - i * spacing) / spacing;
    float fy = (p.y - j * spacing) / spacing;
    float fz = (p.z - k * spacing) / spacing;

    long long idx1 = (k * grid_size + j) * grid_size + i;
    long long idx2 = (k * grid_size + j + 1) * grid_size + i;
    long long idx3 = (k * grid_size + j + 1) * grid_size + i + 1;
    long long idx4 = (k * grid_size + j) * grid_size + i + 1;

    densities[idx2] += weights[idx] * ((1 - fx) * (1 - fy) * fz); // Removed __syncthreads() here
    densities[idx1] += weights[idx] * ((1 - fx) * (1 - fy) * (1 - fz));
    densities[idx3] += weights[idx] * ((1 - fx) * fy * fz);
    densities[idx4] += weights[idx] * ((1 - fx) * fy * (1 - fz));
}
