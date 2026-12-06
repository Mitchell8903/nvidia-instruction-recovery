// task: Update a color function for multi-fluid flow (VOF, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vof_value: [0, 1] representing volume of fluid
// bounds: none
// launch: one block per thread; grid-stride loop over all threads
extern "C" __global__ void kernel_entry(float* colors, const float* vof_values) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= blockDim.x * gridDim.x) return;

    float vof_value = vof_values[tid];

    // Ensure bounds
    if (vof_value < 0.0f || vof_value > 1.0f) {
        colors[tid] = 0.0f; // Default to black for out-of-bounds values
        return;
    }

    // Compute color based on VOF value
    float red = vof_value * 255.0f;
    float green = (1.0f - vof_value) * 255.0f;
    colors[tid] = (red + green) / 255.0f; // Grayscale interpolation
}
