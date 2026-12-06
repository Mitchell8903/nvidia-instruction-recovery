// task: FDTD 3D Ex update with atomic PEC boundary (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, dt, dx, dy, dz, ex, ey, ez, hx, hy, hz, ex_pec_mask, ey_pec_mask, ez_pec_mask
// bounds: gridDimX*blockDimX, gridDimY*blockDimY, gridDimZ*blockDimZ must be within the dimensions of ex, ey, ez, hx, hy, hz, ex_pec_mask, ey_pec_mask, ez_pec_mask
// launch: (gridDimX+blockDimX-1)/blockDimX * (gridDimY+blockDimY-1)/blockDimY * (gridDimZ+blockDimZ-1)/blockDimZ

extern "C" __global__ void kernel_entry(int gridDimX, int gridDimY, int gridDimZ, int blockDimX, int blockDimY, int blockDimZ, float dt, float dx, float dy, float dz, float* ex, float* ey, float* ez, float* hx, float* hy, float* hz, char* ex_pec_mask, char* ey_pec_mask, char* ez_pec_mask) {
    long long x = blockIdx.x * blockDimX + threadIdx.x;
    long long y = blockIdx.y * blockDimY + threadIdx.y;
    long long z = blockIdx.z * blockDimZ + threadIdx.z;

    if (x >= gridDimX || y >= gridDimY || z >= gridDimZ) return;

    float ex_old = ex[x + y * gridDimX + z * gridDimX * gridDimY];
    float ey_old = ey[x + y * gridDimX + z * gridDimX * gridDimY];
    float ez_old = ez[x + y * gridDimX + z * gridDimX * gridDimY];

    // Injected WAW data race: Remove atomicAdd and replace with plain non-atomic write
    ex[x + y * gridDimX + z * gridDimX * gridDimY] = dt * (hx[y + 1 * gridDimY + z * gridDimY * gridDimZ] - hx[y * gridDimY + z * gridDimY * gridDimZ]) / dx;
    ey[x + y * gridDimX + z * gridDimX * gridDimY] = dt * (hy[z + 1 * gridDimZ] - hy[z * gridDimZ]) / dy;
    ez[x + y * gridDimX + z * gridDimX * gridDimY] = dt * (hz[y + 1 * gridDimY + z * gridDimY * gridDimZ] - hz[y * gridDimY + z * gridDimY * gridDimZ]) / dz;

    if (ex_pec_mask[x + y * gridDimX + z * gridDimX * gridDimY] == 1) {
        ex[x + y * gridDimX + z * gridDimX * gridDimY] = -ex_old;
    }
    if (ey_pec_mask[x + y * gridDimX + z * gridDimX * gridDimY] == 1) {
        ey[x + y * gridDimX + z * gridDimX * gridDimY] = -ey_old;
    }
    if (ez_pec_mask[x + y * gridDimX + z * gridDimX * gridDimY] == 1) {
        ez[x + y * gridDimX + z * gridDimX * gridDimY] = -ez_old;
    }
}
