// task: Simulate `float` glacier calving rates from terminus position.
// injection_type: safe

#include <cuda_runtime.h>

// args:   terminus_positions: array of glacier terminus positions, float* (in)
// bounds: grid size is [width x height], both dimensions are at least 2
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* terminus_positions, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return; // Bounds check

    const int idx = y * width + x;
    float& current_position = terminus_positions[idx];

    // Simulate calving rate (simplified example)
    float calving_rate = 0.0f;
    if (current_position < 0.0f) {
        calving_rate = -current_position;
    }

    // Update position (simplified example)
    current_position -= calving_rate;

    __syncthreads(); // Ensure all writes are complete before reading
}
