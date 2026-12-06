// task: 3D FDM explicit for elasticity equations (displacement update, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define STRESS_KERNEL

extern "C" __global__ void kernel_entry(
    const float* u,
    float* du,
    const float* K,
    int nx, int ny, int nz,
    float dt)
{
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) {
        return;
    }

    float du_x, du_y, du_z;

    // Calculate stress at each direction
    if (ix > 0 && ix < nx - 1) {
        du_x = dt * (K[0] * (u[(ix + 1)*ny*nz + iy*nz + iz] - u[(ix - 1)*ny*nz + iy*nz + iz]));
    } else if (ix == 0) {
        du_x = dt * (K[0] * (u[ix*ny*nz + iy*nz + iz] - 2.0f*u[ix*ny*nz + iy*nz + iz]));
    } else {
        du_x = dt * (K[0] * (-u[(ix - 1)*ny*nz + iy*nz + iz] - u[ix*ny*nz + iy*nz + iz]));
    }

    if (iy > 0 && iy < ny - 1) {
        du_y = dt * (K[1] * (u[ix*ny*nz + (iy + 1)*nz + iz] - u[ix*ny*nz + (iy - 1)*nz + iz]));
    } else if (iy == 0) {
        du_y = dt * (K[1] * (u[ix*ny*nz + iy*nz + iz] - 2.0f*u[ix*ny*nz + iy*nz + iz]));
    } else {
        du_y = dt * (K[1] * (-u[ix*ny*nz + (iy - 1)*nz + iz] - u[ix*ny*nz + iy*nz + iz]));
    }

    if (iz > 0 && iz < nz - 1) {
        du_z = dt * (K[2] * (u[ix*ny*nz + iy*nz + (iz + 1)] - u[ix*ny*nz + iy*nz + (iz - 1)]));
    } else if (iz == 0) {
        du_z = dt * (K[2] * (u[ix*ny*nz + iy*nz + iz] - 2.0f*u[ix*ny*nz + iy*nz + iz]));
    } else {
        du_z = dt * (K[2] * (-u[ix*ny*nz + iy*nz + (iz - 1)] - u[ix*ny*nz + iy*nz + iz]));
    }

    __syncthreads(); // Barrier divergence injected here

    // Update displacement
    du[ix*ny*nz + iy*nz + iz] = du_x + du_y + du_z;
}
