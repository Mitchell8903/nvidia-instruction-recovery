// task: Calculate 3D pressure gradient using centered differences (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pressure: input 3D array of double precision pressure values
// bounds: pressure is a 3D array with dimensions [x_dim][y_dim][z_dim]
// launch: gridDim.x * blockDim.x >= x_dim, gridDim.y * blockDim.y >= y_dim, gridDim.z * blockDim.z >= z_dim
extern "C" __global__ void kernel_entry(double* pressure, double* grad_x, double* grad_y, double* grad_z, int x_dim, int y_dim, int z_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= 0 && idx < x_dim && idy >= 0 && idy < y_dim && idz >= 0 && idz < z_dim) {
        double dxm, dxp, dym, dyp, dzm, dzp;
        
        if (idx > 0) dxm = pressure[idx - 1 + idy * x_dim + idz * x_dim * y_dim];
        else dxm = pressure[0 + idy * x_dim + idz * x_dim * y_dim];
        if (idx < x_dim - 1) dxp = pressure[idx + 1 + idy * x_dim + idz * x_dim * y_dim];
        else dxp = pressure[x_dim - 1 + idy * x_dim + idz * x_dim * y_dim];

        if (idy > 0) dym = pressure[idx + (idy - 1) * x_dim + idz * x_dim * y_dim];
        else dym = pressure[idx + 0 * x_dim + idz * x_dim * y_dim];
        if (idy < y_dim - 1) dyp = pressure[idx + (idy + 1) * x_dim + idz * x_dim * y_dim];
        else dyp = pressure[idx + (y_dim - 1) * x_dim + idz * x_dim * y_dim];

        if (idz > 0) dzm = pressure[idx + idy * x_dim + (idz - 1) * x_dim * y_dim];
        else dzm = pressure[idx + idy * x_dim + 0 * x_dim * y_dim];
        if (idz < z_dim - 1) dzp = pressure[idx + idy * x_dim + (idz + 1) * x_dim * y_dim];
        else dzp = pressure[idx + idy * x_dim + (z_dim - 1) * x_dim * y_dim];

        // Removed __syncthreads() to introduce WAR race
        grad_x[idx + idy * x_dim + idz * x_dim * y_dim] = (dxp - dxm) / 2.0;
        grad_y[idx + idy * x_dim + idz * x_dim * y_dim] = (dyp - dym) / 2.0;
        grad_z[idx + idy * x_dim + idz * x_dim * y_dim] = (dzp - dzm) / 2.0;
    }
}
