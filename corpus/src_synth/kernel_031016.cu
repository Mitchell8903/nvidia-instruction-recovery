// task: Apply PML absorbing boundary condition 2D (velocity update), double precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_u: input velocity field, out_u: output velocity field, pml: PML coefficients, dx: grid spacing, dt: time step
// bounds: in_u and out_u are 2D arrays with dimensions [nx][ny], pml is 1D array with length 4 (left, right, top, bottom), nx and ny > 0
// launch: blockDim.x = 32, blockDim.y = 8, gridDim.x = (nx + 31) / 32, gridDim.y = (ny + 7) / 8

extern "C" __global__ void kernel_entry(double* in_u, double* out_u, const double* pml, const double dx, const double dt) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < 2 || ix >= gridDim.x * blockDim.x - 1 || iy < 2 || iy >= gridDim.y * blockDim.y - 1) {
        return;
    }

    long long idx = iy * gridDim.x * blockDim.x + ix;

    double du_x = in_u[idx] - in_u[idx - 1];
    double du_y = in_u[idx] - in_u[idx - gridDim.x * blockDim.x];

    out_u[idx] = dt * (pml[0] * du_x + pml[2] * du_y) / dx; // Removed atomic operation
}
