// task: Compute 3D divergence of the wind field in spherical coordinates (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* v, double* w, double* div, double R, int Nx, int Ny, int Nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= Nx || j >= Ny || k >= Nz) return;

    double r_i = R * ((double)i / (Nx - 1));
    double phi_j = 2.0 * M_PI * ((double)j / (Ny - 1));
    double theta_k = acos(1.0 - 2.0 * ((double)k + 0.5) / Nz);

    double u_i = u[i * Ny * Nz + j * Nz + k];
    double v_i = v[i * Ny * Nz + j * Nz + k];
    double w_i = w[i * Ny * Nz + j * Nz + k];

    double div_i = (1.0 / (r_i * sin(theta_k))) *
                   ((u_i * sin(phi_j) - u[(i - 1) * Ny * Nz + j * Nz + k] * sin(phi_j)) / r_i +
                    v_i * cos(phi_j) - v[i * Ny * Nz + (j - 1) * Nz + k] * cos(phi_j) / sin(phi_j) +
                    (w_i * cos(theta_k) - w[i * Ny * Nz + j * Nz + (k - 1)] * cos(theta_k)) /
                     (r_i * sin(theta_k)));

    div[i * Ny * Nz + j * Nz + k] = div_i;
}
