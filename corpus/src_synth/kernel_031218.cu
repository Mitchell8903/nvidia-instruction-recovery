// task: Apply Neumann boundary condition to flux field (double, stencil modification)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u[0]: input flux field, output flux field
// bounds: u is a 2D array with dimensions (nx, ny)
// launch: gridDim.x = ceil(nx/32), blockDim.x = 32; gridDim.y = ceil(ny/32), blockDim.y = 32

__device__ double stencil_neumann(double *u, int nx, int ny, int i, int j) {
    if (i == 0 || i == nx - 1) return u[j * nx + i];
    if (j == 0 || j == ny - 1) return u[j * nx + i];
    double sum = u[(j-1) * nx + i] + u[(j+1) * nx + i] + u[j * nx + (i-1)] + u[j * nx + (i+1)];
    return sum / 4.0;
}

extern "C" __global__ void kernel_entry(double *u, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < nx && j < ny) {
        u[j * nx + i + 1] = stencil_neumann(u, nx, ny, i, j); // Out-of-bounds write here
    }
}
