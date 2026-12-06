// task: 3D FDM for wave equation with time-varying source term (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_size_x, grid_size_y, grid_size_z - dimensions of the grid
// bounds: 0 <= x < grid_size_x, 0 <= y < grid_size_y, 0 <= z < grid_size_z
// launch: any grid and block size is acceptable

extern "C" __global__ void kernel_entry(
    double* u,
    const double* u_prev,
    const double* source_term,
    int grid_size_x,
    int grid_size_y,
    int grid_size_z,
    double dt, double dx2, double dy2, double dz2
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < grid_size_x && y < grid_size_y && z < grid_size_z) {
        long long idx = z * grid_size_x * grid_size_y + y * grid_size_x + x;
        double new_u = dt / dx2 * (u_prev[idx - 1] + u_prev[idx + 1]) +
                       dt / dy2 * (u_prev[idx - grid_size_x] + u_prev[idx + grid_size_x + 1]) + // Out-of-bounds read
                       dt / dz2 * (u_prev[idx - grid_size_x * grid_size_y] + u_prev[idx + grid_size_x * grid_size_y]) -
                       u_prev[idx];
        new_u += source_term[idx] * dt;
        u[idx] = new_u;
    }
}
