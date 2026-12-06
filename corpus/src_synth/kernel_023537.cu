// task: 3D ADI solver Z-sweep (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input/output array of size nx * ny * nz
// bounds: nx, ny, nz are positive integers
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z == nz

extern "C" __global__ void kernel_entry(float* u, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    const int idx_n = (idx + 1) % nx;
    const int idy_n = (idy + 1) % ny;
    const int idz_n = (idz + 1) % nz;

    u[idz * nx * ny + idy * nx + idx] += (
        u[idz * nx * ny + idy * nx + idx_n] -
        u[idz * nx * ny + idy * nx + idx - 1]
    ) / (float)(idx_n - idx) +
    (
        u[(idz + 1) * nx * ny + idy * nx + idx] -
        u[(idz - 1) * nx * ny + idy * nx + idx]
    ) / (float)(idz_n - idz);
}
