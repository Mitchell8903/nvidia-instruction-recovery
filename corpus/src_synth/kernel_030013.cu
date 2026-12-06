// task: Identify "ghost" edges that need to be removed after initial bounding triangle (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Define the neighborhood
    const int indices[] = {
        y * width + x - 1, y * width + x, y * width + x + 1,
        (y - 1) * width + x - 1, (y - 1) * width + x, (y - 1) * width + x + 1,
        (y + 1) * width + x - 1, (y + 1) * width + x, (y + 1) * width + x + 1
    };

    // Initialize count of ghost edges
    int ghost_count = 0;

    for (int i = 0; i < 9; ++i) {
        const int idx = indices[i];
        if (idx < 0 || idx >= width * height) continue;
        if (input[idx] == -1.0f) { // Assuming -1.0 indicates a ghost edge
            ghost_count++;
        }
    }

    // Mark the center point with the number of ghost edges it has
    output[y * width + x] = static_cast<float>(ghost_count);
}
