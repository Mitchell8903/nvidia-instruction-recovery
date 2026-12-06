// task: Detect free surface particles based on density gradient magnitude (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* densities, char* free_surface_mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    float dx = 0.0f, dy = 0.0f;

    if (x > 0) {
        dx += densities[idx] - densities[idx - 1];
    }
    if (x < width - 1) {
        dx -= densities[idx] - densities[idx + 1];
    }
    if (y > 0) {
        dy += densities[idx] - densities[idx - width];
    }
    if (y < height - 1) {
        dy -= densities[idx] - densities[idx + width];
    }

    float gradient_magnitude = dx * dx + dy * dy;

    free_surface_mask[idx] = (gradient_magnitude > 0.0f) ? 1 : 0;
}
