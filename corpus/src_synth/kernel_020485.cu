// task: Compute the electron density rho(r) on a grid from basis function values and density matrix, double.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* rho, const double* basis, const double* density_matrix, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int i = idx / (ny * nz);
    int j = (idx / nz) % ny;
    int k = idx % nz;

    double value = 0.0;
    for (int m = 0; m < nx; ++m) {
        for (int n = 0; n < ny; ++n) {
            for (int o = 0; o < nz; ++o) {
                long long basis_idx = (i * nx + j) * nz + k;
                long long matrix_idx = m * (ny * nz) + n * nz + o;
                value += basis[basis_idx] * density_matrix[matrix_idx];
            }
        }
    }

    if (threadIdx.x < 1024) {
        __syncthreads();
    }

    rho[idx] = value;
}
