// task: FDTD 3D Hy update with CPML (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_Hx, float* d_Hy, float* d_Hz,
    const float* d_Ex, const float* d_Ey, const float* d_Ez,
    const float* d_Dx, const float* d_Dy, const float* d_Dz,
    int nx, int ny, int nz,
    float dt, float inv_dt) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) {
        return;
    }

    long long idx_Hx = ix + iy * nx + iz * nx * ny;
    long long idx_Hy = (ix + 1) + iy * nx + iz * nx * ny;
    long long idx_Hz = ix + (iy + 1) * nx + iz * nx * ny;

    long long idx_Ex = ix - 1 + iy * nx + iz * nx * ny;
    long long idx_Ey = ix + (iy - 1) * nx + iz * nx * ny;
    long long idx_Ez = ix + iy * nx + (iz - 1) * nx * ny;

    float Ex = d_Ex[idx_Ex];
    float Ey = d_Ey[idx_Ey];
    float Ez = d_Ez[idx_Ez];

    float Dx = d_Dx[idx_Hx];
    float Dy = d_Dy[idx_Hy];
    float Dz = d_Dz[idx_Hz];

    float Hx = dt * (Dx - Ex);
    float Hy = dt * (Dy - Ey);
    float Hz = dt * (Dz - Ez);

    d_Hx[idx_Hx] += inv_dt * Hx;
    d_Hy[idx_Hy] += inv_dt * Hy;
    d_Hz[idx_Hz] += inv_dt * Hz;
}
