// task: Apply boundary conditions to velocities (e.g., no-slip, free-slip, float3)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* velocities, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Boundary conditions: no-slip at the walls
    if (y == 0 || y == height - 1) {
        velocities[y * width + x].x = 0.0f;
        velocities[y * width + x].z = 0.0f;
    }

    if (x == 0 || x == width - 1) {
        velocities[y * width + x].y = 0.0f; // OOB write: change to velocities[y * width + x].y = 0.0f;
        velocities[y * width + x].z = 0.0f; // This line is redundant and will not cause an out-of-bounds access
    }
}
