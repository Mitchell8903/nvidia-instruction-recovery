// task: Compute block-wise derivatives of density with respect to nuclear coordinates on a grid, double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_rho: output gradient array (double), rho: input density array (double),
//         dx: spacing between grid points in x direction (double), dy: spacing between grid points in y direction (double),
//         dz: spacing between grid points in z direction (double)
// bounds: 0 <= x, y, z < grid dimensions
// launch: (gridDim.x * blockDim.x) * (gridDim.y * blockDim.y) * (gridDim.z * blockDim.z) should cover the entire grid
extern "C" __global__ void kernel_entry(double* d_rho, const double* rho, double dx, double dy, double dz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= gridDim.x || idy >= gridDim.y || idz >= gridDim.z) {
        return;
    }

    int x = static_cast<int>(idx);
    int y = static_cast<int>(idy);
    int z = static_cast<int>(idz);

    double rho_val = rho[x + y * gridDim.x + z * gridDim.x * gridDim.y];
    double grad_x, grad_y, grad_z;

    if (x > 0) {
        grad_x = (rho[x + 1 + y * gridDim.x + z * gridDim.x * gridDim.y] - rho_val) / dx;
    } else {
        grad_x = 0.0;
    }

    __syncthreads(); // Injected barrier

    if (y > 0) {
        grad_y = (rho[x + y + 1 * gridDim.x + z * gridDim.x * gridDim.y] - rho_val) / dy;
    } else {
        grad_y = 0.0;
    }

    __syncthreads(); // Injected barrier

    if (z > 0) {
        grad_z = (rho[x + y * gridDim.x + z + 1 * gridDim.x * gridDim.y] - rho_val) / dz;
    } else {
        grad_z = 0.0;
    }

    __syncthreads(); // Injected barrier

    d_rho[x + y * gridDim.x + z * gridDim.x * gridDim.y] = grad_x + grad_y + grad_z;
}
