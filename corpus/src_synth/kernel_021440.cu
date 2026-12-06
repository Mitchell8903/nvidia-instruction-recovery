// task: Apply boundary checks to float grey wolf positions after update
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos: float pointer to grey wolf positions
// bounds: pos points to an array of 2D floats, grid size is (width, height)
// launch: width * height threads
extern "C" __global__ void kernel_entry(float* pos, int width, int height) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= width * height) return;

    // Extract x and y coordinates
    long long x = idx % width;
    long long y = idx / width;

    // Boundary checks
    if (x < 0 || x >= width || y < 0 || y >= height) {
        pos[idx] = -1.0f; // Invalid position marker
        return;
    }

    // Example update operation: move slightly in a random direction
    float dx = __sinf(static_cast<float>(idx)) * 0.1f;
    float dy = __cosf(static_cast<float>(idx)) * 0.1f;

    // Update position with boundary checks
    x += static_cast<long long>(dx);
    y += static_cast<long long>(dy);

    // Clamp to bounds
    if (x < 0) x = 0;
    if (x >= width) x = width - 1;
    if (y < 0) y = 0;
    if (y >= height) y = height - 1;

    // Store updated position
    pos[idx] = static_cast<float>(x * width + y);
}
