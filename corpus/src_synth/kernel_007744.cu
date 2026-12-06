// task: Compute viscous force using a modified kernel for turbulent flows (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field (float), du: force field to compute (float)
// bounds: u is 3D array of size [nx][ny][nz], du must have same dimensions as u
// launch: gridDim.x * blockDim.x = nx, gridDim.y * blockDim.y = ny, gridDim.z * blockDim.z = nz

__device__ float viscosity_kernel(float u1, float u2) {
    return (u1 - u2) * 0.1f; // Simplified viscous force formula
}

extern "C" __global__ void kernel_entry(const float* u, float* du, int nx, int ny, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    // Compute x-component
    du[idx * ny * nx + idy * nx + idz] += viscosity_kernel(u[idz * ny * nx + idy * nx + idx], u[idz * ny * nx + idy * nx + idx + 1]);

    // Compute y-component
    du[idx * ny * nx + idy * nx + idz] += viscosity_kernel(u[idz * ny * nx + idy * nx + idx], u[idz * ny * nx + (idy + 1) * nx + idx]);

    // Compute z-component
    du[idx * ny * nx + idy * nx + idz] += viscosity_kernel(u[idz * ny * nx + idy * nx + idx], u[(idz + 1) * ny * nx + idy * nx + idx]);
}
