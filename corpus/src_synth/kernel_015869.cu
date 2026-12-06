// task: Calculate `float` ocean geostrophic velocity from density.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* d_density, int width, int height
// bounds: width > 0, height > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* d_density, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float density = d_density[idx * height + idy];

    // Calculate geostrophic velocity
    float v_geostrophic = density * 9.81f / (2 * M_PI); // Simplified model

    // WAW data race vulnerability: non-atomic write to the same memory address
    d_density[idx * height + idy] = threadIdx.x; // Replace with a plain non-atomic write
}
