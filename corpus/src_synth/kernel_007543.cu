// task: Detect and remove isolated or out-of-bounds particles (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* particles - input particles array; int n_particles - number of particles; int width - grid width; int height - grid height
// bounds: 0 <= particles[i] < width * height for all i
// launch: gridDim.x * blockDim.x >= n_particles

extern "C" __global__ void kernel_entry(int* particles, int n_particles, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    const int particle = particles[idx];
    const int x = particle % width;
    const int y = particle / width;

    bool is_isolated = true;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                is_isolated = false;
                break;
            }
        }
    }

    if (is_isolated) particles[idx] = -1; // Mark isolated particle
}
