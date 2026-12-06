// task: 2D FDM for phase-field method (Allen-Cahn, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array, out: output array, Nx: width of grid, Ny: height of grid, dt: time step, D: diffusion coefficient
// bounds: all indices are within [0, Nx) x [0, Ny)
// launch: 1D block and grid size to match the grid dimensions

extern "C" __global__ void kernel_entry(float* in, float* out, int Nx, int Ny, float dt, float D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= Nx || idy >= Ny) return;

    long long linearIdx = idy * static_cast<long long>(Nx) + idx;

    float laplacian = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = idx + dx;
            int ny = idy + dy;

            // Bounds check
            if (nx < 0 || nx >= Nx || ny < 0 || ny >= Ny) continue;

            laplacian += in[ny * static_cast<long long>(Nx) + nx];
        }
    }

    __syncthreads(); // <-- Injected barrier-divergence bug

    laplacian /= 9.0f; // Average over the 3x3 neighborhood

    out[linearIdx] = in[linearIdx] - D * dt * laplacian;
}
