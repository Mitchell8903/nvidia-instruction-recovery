// task: Set up initial velocities for a solid body rotation (float3).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float3 *vel: output velocity array, int nx: grid size along x, int ny: grid size along y, int nz: grid size along z, float omega: angular velocity
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx+32-1)/32 * (ny+32-1)/32 * (nz+32-1)/32
extern "C" __global__ void kernel_entry(float3 *vel, int nx, int ny, int nz, float omega) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    // Compute the position relative to the center
    float x = ix - (nx - 1.0f) / 2.0f;
    float y = iy - (ny - 1.0f) / 2.0f;
    float z = iz - (nz - 1.0f) / 2.0f;

    // Compute the velocity using the solid body rotation formula
    vel[ix + iy * nx + iz * nx * ny] = make_float3(-omega * y, omega * x, 0.0f);
}
