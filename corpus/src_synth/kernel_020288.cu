// task: Identify critical points in an electron density map (float, Hessian analysis)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_density: input electron density map (float)
// bounds: d_density is a 3D array with dimensions Nx x Ny x Nz
// launch: gridDim.x * blockDim.x >= Nx, gridDim.y * blockDim.y >= Ny, gridDim.z * blockDim.z >= Nz

extern "C" __global__ void kernel_entry(float* d_density) {
    const int Nx = gridDim.x * blockDim.x;
    const int Ny = gridDim.y * blockDim.y;
    const int Nz = gridDim.z * blockDim.z;

    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) return;

    const long long index = static_cast<long long>(ix) * Ny * Nz + iy * Nz + iz;

    float density = d_density[index];

    // Simple Hessian analysis for critical points
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    if (ix > 0 && ix < Nx - 1) dx = d_density[index + 1] - d_density[index - 1];
    if (iy > 0 && iy < Ny - 1) dy = d_density[index + Nz] - d_density[index - Nz];
    if (iz > 0 && iz < Nz - 1) dz = d_density[index + Nz * Ny] - d_density[index - Nz * Ny];

    float hessian_xx = dx / 2.0f;
    float hessian_yy = dy / 2.0f;
    float hessian_zz = dz / 2.0f;

    // Check for critical points
    if (hessian_xx == 0.0f && hessian_yy == 0.0f && hessian_zz == 0.0f) {
        // Critical point logic here
    }

    __syncthreads();

    // Introduce out-of-bounds write vulnerability
    d_density[index + 1] = density; // Shifted write index by +1
}
