// task: Monte Carlo Integration for float 3D sphere volume (f(x,y,z)=1 inside sphere) with global atomic sum using Halton sequences
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float halton(int index, int base) {
    float result = 0.0f;
    float f = 1.0f / base;
    while (index > 0) {
        result += f * (index % base);
        index /= base;
        f /= base;
    }
    return result;
}

__device__ bool is_in_sphere(float x, float y, float z, float radius) {
    return x*x + y*y + z*z <= radius*radius;
}

extern "C" __global__ void kernel_entry(
    int num_samples,
    char *output_buffer,
    float radius,
    float center_x,
    float center_y,
    float center_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Generate Halton sequence for each dimension
    float x_halton = halton(idx, 2);
    float y_halton = halton(idx, 3);
    float z_halton = halton(idx, 5);

    // Scale and translate to the sphere's volume
    float x = center_x + (x_halton - 0.5f) * 2.0f * radius;
    float y = center_y + (y_halton - 0.5f) * 2.0f * radius;
    float z = center_z + (z_halton - 0.5f) * 2.0f * radius;

    // Monte Carlo integration
    if (is_in_sphere(x, y, z, radius)) {
        atomicAdd(reinterpret_cast<unsigned int*>(output_buffer), 1);
    }
}
