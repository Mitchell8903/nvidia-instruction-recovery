// task: Determine `double` atmospheric turbulent kinetic energy.
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: float* - input velocity field, v: float* - input velocity field, w: float* - input velocity field,
// bounds: 3D grid with dimensions (nx, ny, nz), assuming periodic boundary conditions.
// launch: Launch configuration must provide grid and block sizes that cover the entire domain.

extern "C" __global__ void kernel_entry(float *u, float *v, float *w, double *tke, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    long long i = idx % nx;
    long long j = (idx / nx) % ny;
    long long k = idx / (nx * ny);

    // Calculate the grid indices for the neighboring points
    int i_p1 = (i + 1) % nx;
    int j_p1 = (j + 1) % ny;
    int k_p1 = (k + 1) % nz;

    int i_m1 = (i - 1 + nx) % nx;
    int j_m1 = (j - 1 + ny) % ny;
    int k_m1 = (k - 1 + nz) % nz;

    // Calculate the velocities at the neighboring points
    float u_p1 = u[i_p1 * ny * nz + j * nz + k];
    float v_p1 = v[i * ny * nz + j_p1 * nz + k];
    float w_p1 = w[i * ny * nz + j * nz + k_p1];

    float u_m1 = u[i_m1 * ny * nz + j * nz + k];
    float v_m1 = v[i * ny * nz + j_m1 * nz + k];
    float w_m1 = w[i * ny * nz + j * nz + k_m1];

    // Calculate the velocity gradients
    float du_dx = u_p1 - u_m1;
    float dv_dy = v_p1 - v_m1;
    float dw_dz = w_p1 - w_m1;

    // Calculate the turbulent kinetic energy
    double tke_val = 0.5 * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz);

    // Store the turbulent kinetic energy at the current point
    tke[idx] = tke_val;
}
