// task: 3D Acoustic FDM 7-point stencil with PML coefficients, double precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u_prev, double* u_curr, double* pml_coeffs, long long nx, long long ny, long long nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < nx && idy < ny && idz < nz) {
        double val = 0.0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                for (int k = -1; k <= 1; ++k) {
                    long long ni = idx + i;
                    long long nj = idy + j;
                    long long nk = idz + k;

                    if (ni >= 0 && ni < nx && nj >= 0 && nj < ny && nk >= 0 && nk < nz) {
                        val += u_prev[nk * nx * ny + nj * nx + ni] * pml_coeffs[(k+1) * 9 + (j+1) * 3 + (i+1)];
                    }
                }
            }
        }

        // Removed __syncthreads() to introduce WAR data race
        u_curr[idz * nx * ny + idy * nx + idx] = val;
    }
}
