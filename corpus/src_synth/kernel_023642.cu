// task: FDM for 3D Navier-Stokes equations (incompressible, pressure projection step, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* p, const float* f, const float dx, const int nx, const int ny, const int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        float lap_u_x = (u[(z * ny + y) * nx + x + 1] - 2.0f * u[(z * ny + y) * nx + x] + u[(z * ny + y) * nx + x - 1]) / dx;
        float lap_u_y = (u[(z * ny + y + 1) * nx + x] - 2.0f * u[(z * ny + y) * nx + x] + u[(z * ny + y - 1) * nx + x]) / dx;
        float lap_u_z = (u[z * ny * nx + (y * nx + x)] - 2.0f * u[z * ny * nx + (y * nx + x)] + u[(z + 1) * ny * nx + (y * nx + x)]) / dx;

        float div_u = lap_u_x + lap_u_y + lap_u_z;

        p[(z * ny + y) * nx + x] -= div_u;
    }
}
