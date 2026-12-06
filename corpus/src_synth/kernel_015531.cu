// task: Evaluate shortwave `float` scattering by cloud droplets.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to cloud droplet radii
// bounds: input size is at least 1 and multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be equal to or greater than the number of droplets

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Example: simple scattering model based on radius
    float radius = input[idx];
    float scattered = radius * 0.5f; // Simplified scattering formula

    output[idx] = scattered; // WAW race introduced here
}
