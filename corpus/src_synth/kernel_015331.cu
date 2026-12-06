// task: Compute `float` stress tensor components for a viscous fluid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: velocity field (3 channels per element), dt: time step, rho: density, mu: viscosity
// bounds: u is 3D array with dimensions [nx][ny][nz], nx, ny, nz > 0
// launch: gridDim.x = ceil(nx/bsz), blockDim.x = bsz; gridDim.y = ceil(ny/bsz), blockDim.y = bsz; gridDim.z = ceil(nz/bsz), blockDim.z = bsz

__device__ float laplacian(float* u, int idx, int nx, int ny, int nz) {
    float lapl = 0.0f;
    int dx = (idx % nx + nx - 1) % nx;
    int dy = ((idx / nx) % ny + ny - 1) % ny;
    int dz = ((idx / (nx * ny)) % nz + nz - 1) % nz;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if (!(i == 0 && j == 0 && k == 0)) {
                    int neighbor_idx = ((idx / (nx * ny)) + k) * nx * ny + ((idx / nx) + j) * nx + dx + i;
                    lapl += u[neighbor_idx];
                }
            }
        }
    }

    lapl /= (6.0f * nx * ny * nz);
    return lapl;
}

extern "C" __global__ void kernel_entry(float* u, float* stress, int nx, int ny, int nz, float dt, float rho, float mu) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nx * ny * nz) return;

    float lap_u_x = laplacian(u, idx, nx, ny, nz);
    float lap_u_y = laplacian(u, idx + 1, nx, ny, nz); // OOB READ
    float lap_u_z = laplacian(u, idx + nx * ny, nx, ny, nz);

    stress[idx] = mu * (2.0f * lap_u_x + lap_u_y + lap_u_z) - rho * dt * u[idx];
}
