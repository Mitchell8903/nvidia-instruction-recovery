// task: FDTD 3D Ez update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   Ez: output array for E field component z
// bounds: Ez[0..nx-1][0..ny-1][0..nz-1] is valid memory
// launch: (nx, ny, nz) threads per block, (nx, ny, nz) blocks

__device__ void updateEz(float* Ez, int nx, int ny, int nz, float dt, float dx, float dy, float dz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    Ez[idx + idy * nx + idz * nx * ny] += dt * ((Ez[(idx+1) % nx + idy * nx + idz * nx * ny] - Ez[(idx-1 + nx) % nx + idy * nx + idz * nx * ny]) / dx +
                                             (Ez[idx + (idy+1) % ny * nx + idz * nx * ny] - Ez[idx + (idy-1 + ny) * nx + idz * nx * ny]) / dy +
                                             (Ez[idx + idy * nx + (idz+1) % nz * nx * ny] - Ez[idx + idy * nx + (idz-1 + nz) * nx * ny]) / dz);
}

extern "C" __global__ void kernel_entry(float* Ez, int nx, int ny, int nz, float dt, float dx, float dy, float dz) {
    updateEz(Ez, nx, ny, nz, dt, dx, dy, dz);
}
