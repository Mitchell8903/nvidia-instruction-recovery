// task: Compute 2D divergence of horizontal wind field (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: horizontal wind velocity in x-direction (float pointer)
// bounds: u is a 2D array with dimensions (nx, ny), zero-padded on both sides
// launch: grid size (nx/32, ny/32), block size (32, 32)

__device__ float divergence(float* u, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx - 1 || y >= ny - 1) return 0.0f; // Boundary condition

    float ux = u[y * nx + x];
    float ux_n = u[y * nx + (x + 1)]; // OOB read here
    float uy = u[(y + 1) * nx + x];

    return (ux_n - ux) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* u, int nx, int ny, float* result) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx - 1 || y >= ny - 1) return; // Boundary condition

    float div = divergence(u, nx, ny);
    result[y * (nx - 2) + x] = div;
}
