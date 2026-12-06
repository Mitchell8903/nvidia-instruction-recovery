// task: 2D Elastic FDM 9-point stress-velocity update, double precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u:      velocity field (double)
//         v:      stress field (double)
//         dt:     time step (double)
//         dx2:    spatial step squared in x-direction (double)
//         dy2:    spatial step squared in y-direction (double)
// bounds: u and v are 2D arrays with dimensions [ny][nx], where nx >= 3, ny >= 3
// launch: gridDim.x * blockDim.x should be at least nx-2 and gridDim.y * blockDim.y should be at least ny-2

extern "C" __global__ void kernel_entry(double* u, double* v, double dt, double dx2, double dy2) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (ix < blockDim.x * gridDim.x - 1 && iy < blockDim.y * gridDim.y - 1) {
        const double u_xx = (-v[iy * (blockDim.x * gridDim.x) + ix - 2] + 16.0 * v[iy * (blockDim.x * gridDim.x) + ix - 1]
                             - 30.0 * v[iy * (blockDim.x * gridDim.x) + ix] + 16.0 * v[iy * (blockDim.x * gridDim.x) + ix + 1]
                             - v[iy * (blockDim.x * gridDim.x) + ix + 2]) / dx2;
        const double u_yy = (-v[(iy - 2) * (blockDim.x * gridDim.x) + ix] + 16.0 * v[(iy - 1) * (blockDim.x * gridDim.x) + ix]
                             - 30.0 * v[iy * (blockDim.x * gridDim.x) + ix] + 16.0 * v[(iy + 1) * (blockDim.x * gridDim.x) + ix]
                             - v[(iy + 2) * (blockDim.x * gridDim.x) + ix]) / dy2;
        const double u_xy = (-v[(iy - 1) * (blockDim.x * gridDim.x) + ix - 1] - v[(iy - 1) * (blockDim.x * gridDim.x) + ix + 1]
                             - v[(iy + 1) * (blockDim.x * gridDim.x) + ix - 1] - v[(iy + 1) * (blockDim.x * gridDim.x) + ix + 1]) / (4.0 * dx2);

        u[iy * (blockDim.x * gridDim.x) + ix] += dt * (u_xx + u_yy + u_xy);
    }
}
