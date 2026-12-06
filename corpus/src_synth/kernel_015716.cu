// task: Simulate `float` deep ocean convection with a plume model.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u[0]: float* - output velocity field, d_v[1]: float* - input temperature field, d_w[2]: float* - input salinity field
// bounds: 3D grid (nx, ny, nz), block size (tx, ty, tz)
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz

__device__ float diffusion(float value, float dx2, float dy2, float dz2) {
    return value - (dx2 + dy2 + dz2);
}

extern "C" __global__ void kernel_entry(
    float* d_u,
    float* d_v,
    float* d_w,
    int nx, int ny, int nz,
    float dx2, float dy2, float dz2
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        long long idx = static_cast<long long>(z) * nx * ny + y * nx + x;

        float u = diffusion(d_v[idx], dx2, dy2, dz2);
        float v = diffusion(d_w[idx], dx2, dy2, dz2);

        d_u[idx] = u;  // Removed __syncthreads() here
        d_v[idx] = v;
        d_w[idx] = diffusion(d_u[idx], dx2, dy2, dz2);  // Swap the order of read and write
    }
}
