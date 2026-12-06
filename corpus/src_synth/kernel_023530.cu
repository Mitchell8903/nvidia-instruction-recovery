// task: 2D ADI solver X-sweep (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u - input/output array of size [nx][ny], dt - time step, dx - grid spacing in x, dy - grid spacing in y, nx - number of points in x, ny - number of points in y
// bounds: 0 <= i < nx, 0 <= j < ny
// launch: blockDim.x * blockDim.y = nx, blockDim.z = 1, gridDim.x = (nx + blockDim.x - 1) / blockDim.x, gridDim.y = 1

__device__ void adi_x_sweep(double* u, double dt, double dx, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx) return;

    for (int j = 0; j < ny; ++j) {
        int idx = i * ny + j;
        u[idx] += dt / dx * (u[idx + ny + ny] - 2.0 * u[idx] + u[idx - ny]); // OOB read
    }
}

extern "C" __global__ void kernel_entry(double* u, double dt, double dx, int nx, int ny) {
    adi_x_sweep(u, dt, dx, nx, ny);
}
