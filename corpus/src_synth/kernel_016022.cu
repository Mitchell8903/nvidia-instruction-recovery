// task: Initialize 3D specific humidity field with an exponential profile (float).
// injection_type: safe

// args:   float *h, int nx, int ny, int nz, float scale, float offset
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx+31)/32, (ny+31)/32, (nz+31)/32

#include <cuda_runtime.h>

__device__ float exp_profile(int x, int y, int z, int nx, int ny, int nz, float scale, float offset) {
    float cx = ((float)x / (nx - 1)) * 2.0f - 1.0f;
    float cy = ((float)y / (ny - 1)) * 2.0f - 1.0f;
    float cz = ((float)z / (nz - 1)) * 2.0f - 1.0f;
    return scale * exp(-(cx * cx + cy * cy + cz * cz) / 2.0f) + offset;
}

extern "C" __global__ void kernel_entry(float *h, int nx, int ny, int nz, float scale, float offset) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    h[z * (long long)nx * ny + y * (long long)nx + x] = exp_profile(x, y, z, nx, ny, nz, scale, offset);
}
