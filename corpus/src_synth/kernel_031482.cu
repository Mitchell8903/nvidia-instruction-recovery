// task: Calculate numerical fluxes using Roe solver (float, for compressible flow)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *u, float *flux, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds checks
    if (idx >= nx || idy >= ny) return;

    // Compute indices for neighboring cells
    int i = idx - 1; // Left cell
    int j = idy - 1; // Bottom cell
    int ix = idx + 1; // Right cell
    int iy = idy + 1; // Top cell

    // Bounds checks for neighboring cells
    if (i < 0) i = 0;
    if (j < 0) j = 0;
    if (ix >= nx) ix = nx - 1;
    if (iy >= ny) iy = ny - 1;

    // Load cell data into shared memory for faster access
    __shared__ float s_u[4];
    s_u[0] = u[idy * nx + idx];  // Current cell
    s_u[1] = u[j * nx + ix];   // Bottom-right neighbor
    s_u[2] = u[iy * nx + i];   // Top-left neighbor
    s_u[3] = u[j * nx + i];   // Bottom-left neighbor

    __syncthreads();

    // Compute Roe averages and fluxes (simplified for example)
    float roe_avg = (s_u[0] + s_u[1]) / 2.0f;
    flux[idy * nx + idx] = roe_avg * (s_u[0] - s_u[1]);

    __syncthreads();
}
