// task: Calculate solvent reaction field (self-consistent continuum solvation), iterative, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *rho,
    double *delta_rho,
    double *phi,
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double lambda,
    int max_iter,
    double tol
) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix < nx && iy < ny && iz < nz) {
        long long idx = iz * (long long)ny * nx + iy * nx + ix;

        for (int iter = 0; iter < max_iter; ++iter) {
            double sum = 0.0;
            for (int dx_off = -1; dx_off <= 1; ++dx_off) {
                for (int dy_off = -1; dy_off <= 1; ++dy_off) {
                    for (int dz_off = -1; dz_off <= 1; ++dz_off) {
                        if (dx_off == 0 && dy_off == 0 && dz_off == 0) continue;
                        int nx2 = ix + dx_off, ny2 = iy + dy_off, nz2 = iz + dz_off;
                        if (nx2 < 0 || nx2 >= nx || ny2 < 0 || ny2 >= ny || nz2 < 0 || nz2 >= nz) continue;
                        long long idx2 = nz2 * (long long)ny * nx + ny2 * nx + nx2;
                        sum += phi[idx2];
                    }
                }
            }
            delta_rho[idx] = -lambda * rho[idx] * sum;
        }

        // Removed __syncthreads()

        for (int iter = 0; iter < max_iter; ++iter) {
            double new_phi = phi[idx] + delta_rho[idx];
            if (fabs(new_phi - phi[idx]) < tol) break;
            phi[idx] = new_phi;
        }
    }
}
