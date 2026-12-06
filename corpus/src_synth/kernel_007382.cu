// task: Apply an implicit time integration for advection-diffusion equation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *u, float *u_new, float dx, float dt, float D
// bounds: u and u_new are 2D arrays with dimensions [ny][nx]
// launch: gridDim.x = ceil(nx / blockDim.x), gridDim.y = ceil(ny / blockDim.y)
extern "C" __global__ void kernel_entry(float *u, float *u_new, float dx, float dt, float D) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int nx = blockDim.x * gridDim.x;
    int ny = blockDim.y * gridDim.y;

    int i = tx + bx * blockDim.x;
    int j = ty + by * blockDim.y;

    if (i >= nx || j >= ny) return;

    float laplacian = 0.0f;

    // Compute Laplacian with periodic boundary conditions
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            int ni = (i + di + nx) % nx;
            int nj = (j + dj + ny) % ny;
            laplacian += u[nj * nx + ni];
        }
    }
    laplacian -= 9.0f * u[j * nx + i];

    // Apply advection-diffusion equation
    u_new[(j + 1) * nx + (i + 1)] = u[j * nx + i] - dt * laplacian / (dx * dx) + D * laplacian;
}
