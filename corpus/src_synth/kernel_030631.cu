// task: FDTD 3D velocity update storing to global memory with device-wide synchronization (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vx: input velocity field, vy: input velocity field, vz: input velocity field,
//         dvx: output updated velocity field, dvy: output updated velocity field, dvz: output updated velocity field,
//         dx: grid spacing in x direction, dy: grid spacing in y direction, dz: grid spacing in z direction
// bounds: 1 <= nx <= 2048, 1 <= ny <= 2048, 1 <= nz <= 2048, all indices must be within [0, nx), [0, ny), [0, nz)
// launch: (nx+31)/32 * (ny+31)/32 * (nz+31)/32

__device__ float update_velocity(float vx, float vy, float vz, float dx, float dy, float dz) {
    // Update velocity using simple FDTD formula
    return vx + vy * dz / dy - vz * dx / dx;
}

extern "C" __global__ void kernel_entry(
    float* dvx, float* dvy, float* dvz,
    const float* vx, const float* vy, const float* vz,
    int nx, int ny, int nz, float dx, float dy, float dz
) {
    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= nx || idy >= ny || idz >= nz) return;

    // Calculate indices for neighboring points
    int idx_m1 = idx - 1; if (idx_m1 < 0) idx_m1 = 0;
    int idx_p1 = idx + 1; if (idx_p1 >= nx) idx_p1 = nx - 1;
    int idy_m1 = idy - 1; if (idy_m1 < 0) idy_m1 = 0;
    int idy_p1 = idy + 1; if (idy_p1 >= ny) idy_p1 = ny - 1;
    int idz_m1 = idz - 1; if (idz_m1 < 0) idz_m1 = 0;
    int idz_p1 = idz + 1; if (idz_p1 >= nz) idz_p1 = nz - 1;

    // Load neighboring velocities
    float vx_m1 = vx[idz * ny * nx + idy * nx + idx_m1];
    float vy_m1 = vy[idz * ny * nx + idy_m1 * nx + idx];
    float vz_m1 = vz[idz_m1 * ny * nx + idy * nx + idx];

    float vx_p1 = vx[idz * ny * nx + idy * nx + idx_p1];
    float vy_p1 = vy[idz * ny * nx + idy_p1 * nx + idx];
    float vz_p1 = vz[idz_p1 * ny * nx + idy * nx + idx];

    // Update velocity
    dvx[idz * ny * nx + idy * nx + idx] = update_velocity(vx[idx], vy[idx], vz[idx], dx, dy, dz);
    __syncthreads();  // Removed barrier here
    dvy[idz * ny * nx + idy * nx + idx] = update_velocity(vy[idx], vx[idx], vy[idx], dy, dx, dz);
    dvz[idz * ny * nx + idy * nx + idx] = update_velocity(vz[idx], vy[idx], vz[idx], dz, dy, dx);
}
