// task: FDTD 3D Hy update with subpixel smoothing for PEC (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_hy,
    const float* d_ez,
    const float* d_ey,
    float dx, float dy, float dz,
    int nx, int ny, int nz) {

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    float ez_xp = (x + 1 < nx) ? d_ez[z * ny * nx + y * nx + x + 1] : 0.0f;
    float ez_xm = (x > 0) ? d_ez[z * ny * nx + y * nx + x - 1] : 0.0f;
    float ey_zp = (z + 1 < nz) ? d_ey[(z + 1) * ny * nx + y * nx + x] : 0.0f;
    float ey_zm = (z > 0) ? d_ey[z * ny * nx + y * nx + x] : 0.0f;

    float h_y = (ez_xp - ez_xm) / dx + (ey_zp - ey_zm) / dz;

    // Injected WAW data race
    d_hy[0] = h_y; // All threads write to the same address 0
}
