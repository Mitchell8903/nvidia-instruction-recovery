// task: FDTD 3D pressure update, non-staggered grid (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   px: 3D array of pressure updates, shape (nx, ny, nz)
// bounds: nx, ny, nz are positive integers
// launch: gridDim.x * blockDim.x == nx, gridDim.y * blockDim.y == ny, gridDim.z * blockDim.z == nz

__device__ float update_pressure(float p_i, float p_j, float p_k, float dt) {
    return (p_i + p_j + p_k) / 3.0f - dt;
}

extern "C" __global__ void kernel_entry(float* px, int nx, int ny, int nz, float dt) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) {
        return;
    }

    const int idx = x + y * nx + z * nx * ny;
    float p_i = px[idx];
    float p_j = (y > 0) ? px[idx - nx] : p_i;
    float p_k = (z > 0) ? px[idx - nx * ny] : p_i;

    // Injected WAW data race
    px[idx] = update_pressure(p_i, p_j, p_k + __int_as_float(__float_as_int(px[idx]) ^ 1), dt);
}
