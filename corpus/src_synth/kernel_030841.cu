// task: FDTD 3D velocity update with a localized, frequency-dependent source (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   v: output velocity field [nx][ny][nz] (float)
// bounds: nx > 0, ny > 0, nz > 0, 1 <= x < nx-1, 1 <= y < ny-1, 1 <= z < nz-1
// launch: gridDim.x * blockDim.x >= nx-2, gridDim.y * blockDim.y >= ny-2, gridDim.z * blockDim.z >= nz-2

extern "C" __global__ void kernel_entry(float* v, float* source, int nx, int ny, int nz, float dt) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (ix < nx - 1 && iy < ny - 1 && iz < nz - 1) {
        float dVx = dt * source[ix * ny * nz + iy * nz + iz];
        v[ix * ny * nz + iy * nz + iz] += dVx;
    }
}
