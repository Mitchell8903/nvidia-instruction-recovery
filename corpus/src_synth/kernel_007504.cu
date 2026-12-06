// task: Compute surface tension force using Color Field method (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   h_out: output array to store surface tension forces
// bounds: 0 <= i < width, 0 <= j < height
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float compute_surface_tension_force(float* h, int width, int height, int x, int y) {
    const float k = 1.0f; // spring constant
    float force = 0.0f;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx, ny = y + dy;
            if (nx >= width || ny >= height) continue;

            float dh = h[y * width + x] - h[ny * width + nx];
            force += k * dh * dh;
        }
    }

    return force;
}

extern "C" __global__ void kernel_entry(float* h, float* h_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float force = compute_surface_tension_force(h, width, height, x, y);
    // Remove the if (threadIdx.x == 0) guard
    h_out[y * width + x] = force; // Introduce WAW data race
}
