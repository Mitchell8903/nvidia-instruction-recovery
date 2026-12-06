// task: FDTD 3D Hx update (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_Hx - output Hx field, h - time step, eps - permittivity, dx, dy, dz - grid spacing
// bounds: 0 <= x, y, z < nx, ny, nz
// launch: (nx+16-1)/16 * (ny+16-1)/16 * (nz+16-1)/16 blocks of 16x16x1 threads

__device__ void update_Hx(double* Hx, double h, double eps, int nx, int ny, int nz, long long x, long long y, long long z) {
    if (x < nx && y < ny && z < nz) {
        long long idx = z * nx * ny + y * nx + x;
        Hx[idx] += h / eps * (Hx[idx + 1] - Hx[idx]);
    }
}

extern "C" __global__ void kernel_entry(double* d_Hx, double h, double eps, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    update_Hx(d_Hx, h, eps, nx, ny, nz, x, y, z);
}
