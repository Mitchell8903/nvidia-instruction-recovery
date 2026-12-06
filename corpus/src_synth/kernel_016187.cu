// task: Compute 3D cloud top temperature (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_temperature(float height) {
    // Simplified model for demonstration purposes
    return 280.0f - 6.5f * height;
}

extern "C" __global__ void kernel_entry(
    float* temperatures,   // [out] Temperature array
    const float* heights,     // [in] Height array
    int width,              // Grid width
    int height               // Grid height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int i = idx / width;
    int j = idx % width;

    float temp = calculate_temperature(heights[idx]);
    temperatures[idx] = temp;  // WAW data race here
}
