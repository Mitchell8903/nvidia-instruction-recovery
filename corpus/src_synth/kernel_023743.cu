// task: 3D FDM for level set method advection (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_u: input grid of floats representing velocity field
//         d_phi: output grid of floats representing level set
// bounds: d_u and d_phi are 3D grids with dimensions nx, ny, nz
// launch: Each thread handles one voxel in the output grid

__device__ float interpolate(const float* u, int x, int y, int z, int nx, int ny) {
    // Bilinear interpolation for simplicity
    float v00 = u[(z * ny + y) * nx + x]; // Out-of-bounds READ here: if x == nx-1, accessing u[x+1] is out-of-bounds
    float v10 = u[(z * ny + y) * nx + (x + 1)];
    float v01 = u[((z * ny) + (y + 1)) * nx + x];
    float v11 = u[((z * ny) + (y + 1)) * nx + (x + 1)];
    
    float f0 = ((v11 - v10) * (x - (int)x)) + v10;
    float f1 = ((v01 - v00) * (x - (int)x)) + v00;
    
    return ((f1 - f0) * (y - (int)y)) + f0;
}

extern "C" __global__ void kernel_entry(float* d_phi, const float* d_u, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return; // Bounds check

    float dxdt = interpolate(d_u, x, y, z, nx, ny);
    d_phi[z * ny * nx + y * nx + x] += dxdt;
}
