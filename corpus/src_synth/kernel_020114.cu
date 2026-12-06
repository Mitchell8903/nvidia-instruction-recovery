// task: Advance Allen-Cahn equation for grain growth (float, 5-point stencil, cooperative groups)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float laplacian(float* u, int i, int j, int nx, int ny) {
    return -u[i-1 + j*nx] - u[i+1 + j*nx]
           - u[i + (j-1)*nx] - u[i + (j+1)*nx]
           + 4.0f * u[i + j*nx];
}

extern "C" __global__ void kernel_entry(float* d_u, float h, float dt, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i >= nx-1 || j >= ny-1) return; // Boundary condition

    float lap = laplacian(d_u, i, j, nx, ny);
    d_u[i + j*nx] += dt * lap; // Vulnerability: out-of-bounds write
}
