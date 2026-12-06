// task: Compute temperature change due to viscous dissipation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T_out(float): output array to store temperature changes
// bounds: T_in is a 2D array with dimensions [nx][ny], nx and ny are positive integers
// launch: threads per block must be at least 1x1, grid size must be at least 1x1
extern "C" __global__ void kernel_entry(float* T_out, const float* T_in, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    // Compute temperature change due to viscous dissipation
    float temp_change = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx_idx = idx + dx;
            int ny_idx = idy + dy;

            // Bounds check
            if (nx_idx < 0 || nx_idx >= nx || ny_idx < 0 || ny_idx >= ny) continue;

            temp_change += T_in[ny_idx * nx + nx_idx] - T_in[idy * nx + idx];
        }
    }

    temp_change *= 0.01f; // Viscous dissipation factor

    // Out-of-bounds write vulnerability
    T_out[idy * nx + idx + 1] = temp_change; // Shifted index by +1
}
