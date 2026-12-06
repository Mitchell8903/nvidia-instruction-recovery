// task: 3D FVM flux calculation with boundary condition handling (Neumann, float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* flux, float* u, float* v, float* w, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    float u_val = u[idx + idy * nx + idz * nx * ny]; // Original line
    float v_val = v[idx + idy * nx + idz * nx * ny + 1]; // Injected out-of-bounds read
    float w_val = w[idx + idy * nx + idz * nx * ny];

    // Neumann boundary conditions
    if (idx == 0) u_val = u[1];
    if (idx == nx - 1) u_val = u[nx - 2];
    if (idy == 0) v_val = v[idy];
    if (idy == ny - 1) v_val = v[ny - 2];
    if (idz == 0) w_val = w[idz];
    if (idz == nz - 1) w_val = w[nz - 2];

    flux[idx + idy * nx + idz * nx * ny] = u_val + v_val + w_val;
}
