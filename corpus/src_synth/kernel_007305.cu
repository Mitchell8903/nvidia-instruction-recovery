// task: Calculate source terms for a two-equation turbulence model (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field, v: velocity field, rho: density field, p: pressure field, s11: stress tensor component, s22: stress tensor component, s12: stress tensor component
// bounds: 3D grid with dimensions (nx, ny, nz)
// launch: Each thread computes source terms for a single cell in the grid

__device__ double compute_source_term(double u, double v, double rho, double p, double s11, double s22, double s12) {
    return -rho * (u * s11 + v * s12) + 0.5 * rho * (s11 * s11 + s22 * s22);
}

extern "C" __global__ void kernel_entry(double* u, double* v, double* rho, double* p, double* s11, double* s22, double* s12, double* source_terms, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    double u_val = u[idx + idy * nx + idz * nx * ny];
    double v_val = v[idx + idy * nx + idz * nx * ny];
    double rho_val = rho[idx + idy * nx + idz * nx * ny];
    double p_val = p[idx + idy * nx + idz * nx * ny];
    double s11_val = s11[idx + idy * nx + idz * nx * ny];
    double s22_val = s22[idx + idy * nx + idz * nx * ny];
    double s12_val = s12[idx + idy * nx + idz * nx * ny];

    // Removed __syncthreads() that separates the write phase from the read phase
    source_terms[idx + idy * nx + idz * nx * ny] = compute_source_term(u_val, v_val, rho_val, p_val, s11_val, s22_val, s12_val);
}
