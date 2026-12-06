// task: FDTD 3D Hz update (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(
    float* Hz,
    const float* Ex,
    const float* Ey,
    int nx,
    int ny,
    int nz
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= nx - 1 || y < 1 || y >= ny - 1 || z < 1 || z >= nz - 1) {
        return;
    }

    float Ex_n = Ex[(z * ny + y) * nx + x];
    float Ey_s = Ey[(z * ny + y + 1) * nx + x];
    float Hz_x = (Ey_s - Ey[(z * ny + y) * nx + x]) / (2.0f);
    __syncthreads(); // Missing barrier here
    float Hz_y = (Ex_n - Ex[(z * ny + y) * nx + x]) / (2.0f);

    Hz[(z * ny + y) * nx + x] = clamp(Hz_x, -1.0f, 1.0f);
}
