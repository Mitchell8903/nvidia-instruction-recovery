// task: Initialize 3D ocean temperature with a depth-dependent profile (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* temperatures, const float* depths, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Depth-dependent temperature profile
    float temp_profile = -0.1f * depths[z] + 28.0f; // Example: linearly decreasing temperature with depth

    // Introduce WAW data race by removing atomicity and serialisation guard
    temperatures[(z * height + y) * width + x] = temp_profile;
}
