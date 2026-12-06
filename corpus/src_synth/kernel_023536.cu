// task: 3D ADI solver Y-sweep (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_u: [in] input field from previous time step
//         next_u: [out] output field for current time step
//         dt: [in] time step size
//         dx: [in] spatial step in x direction
//         dy: [in] spatial step in y direction
//         dz: [in] spatial step in z direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz (3D grid)
// launch: blockIdx.x * blockDim.x + threadIdx.x should cover i from 0 to nx-1

__device__ double adi_y_update(double prev_u, double next_u, double dt, double dy) {
    return next_u + dt / (dy * dy) * (prev_u - 2.0 * next_u + next_u);
}

extern "C" __global__ void kernel_entry(double* prev_u, double* next_u, int nx, int ny, int nz, double dt, double dx, double dy, double dz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 0 || i >= nx) return;

    __shared__ double s_next[1];
    s_next[0] = next_u[i * ny * nz];

    for (int j = 1; j < ny - 1; ++j) {
        int idx = i + j * nx;
        s_next[0] = adi_y_update(prev_u[idx], s_next[0], dt, dy);
        next_u[idx] = s_next[0];
    }
}
