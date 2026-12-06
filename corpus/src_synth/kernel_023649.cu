// task: 2D Explicit Leapfrog method for Wave equation (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_out: output grid, size [nx * ny], double*
//         u_in: input grid, size [nx * ny], double*
//         nx: number of grid points in x direction, int
//         ny: number of grid points in y direction, int
//         dx: spatial step in x direction, double
//         dy: spatial step in y direction, double
//         dt: time step, double
// launch: grid stride loop; nx and ny are positive integers
extern "C" __global__ void kernel_entry(double* u_out, const double* u_in, int nx, int ny, double dx, double dy, double dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return;

    __shared__ double s_u[16][16];

    int ix = idx % 16;
    int iy = idy % 16;

    // Load data into shared memory
    s_u[iy][ix] = u_in[idy * nx + idx];
    __syncthreads();

    if (idx < 2 || idy < 2 || idx >= nx - 2 || idy >= ny - 2) return;

    double laplacian = 
        (s_u[(iy + 1) % 16][ix] - 2 * s_u[iy][ix] + s_u[(iy - 1 + 16) % 16][ix]) / (dy * dy) +
        (s_u[iy][(ix + 1) % 16] - 2 * s_u[iy][ix] + s_u[iy][(ix - 1 + 16) % 16]) / (dx * dx);

    u_out[idy * nx + idx + 1] = u_in[idy * nx + idx] + dt * laplacian; // Out-of-bounds write
}
