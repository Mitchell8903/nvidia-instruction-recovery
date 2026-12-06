// task: FDTD 2D update with viscosity term (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   h: time step size, dx: grid spacing in x direction, dy: grid spacing in y direction, nx: number of grid points in x direction, ny: number of grid points in y direction, u: velocity field (2D array)
// bounds: u[0..nx-1][0..ny-1] is defined
// launch: 1D block with blockDim.x = nx/2, blockDim.y = ny/2, gridDim.x = ceil(nx/blockDim.x), gridDim.y = ceil(ny/blockDim.y)

extern "C" __global__ void kernel_entry(float h, float dx, float dy, int nx, int ny, float *u) {
    __shared__ float s_u[16][17];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x * blockDim.x;
    int by = blockIdx.y * blockDim.y;

    int i = bx + tx * 2;
    int j = by + ty * 2;

    if (i >= nx || j >= ny) return;

    // Load data into shared memory
    s_u[ty][tx] = u[i + j * nx];
    s_u[ty][tx + 1] = u[(i + 1) + j * nx];
    s_u[ty + 1][tx] = u[i + (j + 1) * nx];
    s_u[ty + 1][tx + 1] = u[(i + 1) + (j + 1) * nx];

    // Remove the __syncthreads() to introduce WAR race
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        float du_dx = (s_u[ty][tx + 1] - s_u[ty][tx]) / dx;
        float du_dy = (s_u[ty + 1][tx] - s_u[ty][tx]) / dy;

        float viscosity = 0.5f * (du_dx + du_dy);
        u[i + j * nx] += h * viscosity; // This write phase is not synchronized
    }
}
