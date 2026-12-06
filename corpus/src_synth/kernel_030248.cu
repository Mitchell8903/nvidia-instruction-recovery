// task: FDTD 3D Hy update with texture cached material properties (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ h, // Material properties
    float* __restrict__ e, // Electric field
    float* __restrict__ b, // Magnetic field
    float dt,
    float dx,
    int nx,
    int ny,
    int nz) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= nx || idy >= ny || idz >= nz) return;

    // Indices for surrounding points
    const int ixm = idx > 0 ? idx - 1 : idx;
    const int ixm2 = idx < nx - 1 ? idx + 1 : idx;
    const int iym = idy > 0 ? idy - 1 : idy;
    const int iym2 = idy < ny - 1 ? idy + 1 : idy;
    const int izm = idz > 0 ? idz - 1 : idz;
    const int izm2 = idz < nz - 1 ? idz + 1 : idz;

    // Read material properties
    float hx = h[ixm];
    float hy = h[iym];
    float hz = h[izm];

    // Read electric field components
    float ex = e[idx * ny * nz + idy * nz + idz];
    float ey = e[(idx + 1) * ny * nz + idy * nz + idz] - e[idx * ny * nz + idy * nz + idz];
    float ez = e[idx * ny * nz + idy * nz + idz];

    // Read magnetic field components
    float bx = b[idx * ny * nz + idy * nz + idz];
    float by = b[(idx + 1) * ny * nz + idy * nz + idz] - b[idx * ny * nz + idy * nz + idz];
    float bz = b[idx * ny * nz + idy * nz + idz];

    // Update electric field
    ex += dt / hx * (bz - bz);
    ey += dt / hy * (bx - bx);
    ez += dt / hz * (by - by);

    // Write back updated electric field components
    e[idx * ny * nz + idy * nz + idz] = ex;
    e[(idx + 1) * ny * nz + idy * nz + idz] = ey;
    e[idx * ny * nz + (idy + 1) * nz + idz] = ez;
}
