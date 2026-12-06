// task: Evaluate stress field around a crack tip using FEM nodal displacements (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u - displacement vector at nodes (double*), n - number of nodes (int), x - coordinates of nodes (double*), h - element size (double)
// bounds: 0 <= i < n, 0 <= j < 2
// launch: grid-stride loop, equal threads per block

extern "C" __global__ void kernel_entry(double* u, int n, double* x, double h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Local variables for stress calculation
    double Jx, Jy, detJ;
    double dudx, dudy, dvdx, dvdy;

    // Calculate Jacobian and its determinant
    if (i > 0 && i < n - 1) {
        dudx = (u[i + 1] - u[i]) / h;
        dudy = (u[i * 2 + 2] - u[i * 2]) / h;
        dvdx = (u[i + 1 + n * 2] - u[i + n * 2]) / h;
        dvdy = (u[i * 2 + 2 + n * 2] - u[i * 2 + n * 2]) / h;

        Jx = dudx + dvdx;
        Jy = dudy + dvdy;
        detJ = Jx * Jy;
    } else {
        Jx = 0.0;
        Jy = 0.0;
        detJ = 1.0;
    }

    // Calculate stress components
    double sigma_xx, sigma_yy, sigma_xy;
    sigma_xx = (detJ != 0) ? (dudx * Jx + dvdx * Jy) / detJ : 0.0;
    sigma_yy = (detJ != 0) ? (dudy * Jx + dvdy * Jy) / detJ : 0.0;
    sigma_xy = (detJ != 0) ? ((u[i + 1] - u[i]) * (u[i * 2 + 2 + n * 2] - u[i * 2 + n * 2])) / (2 * h * detJ) : 0.0;

    // Write stress components to output array
    u[i * 3 + 3] = sigma_xx; // Removed __syncthreads() here
    u[i * 3 + 4] = sigma_yy;
    u[i * 3 + 5] = sigma_xy;
}
