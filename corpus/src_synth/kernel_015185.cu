// task: Perform `float` 3D velocity field divergence calculation on a staggered grid.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float* data, int x, int y, int z, float dx, float dy, float dz) {
    int xi = __float2int_ru(x + dx);
    int yi = __float2int_ru(y + dy);
    int zi = __float2int_ru(z + dz);

    if (xi < 1 || xi >= blockDim.x - 1 || yi < 1 || yi >= blockDim.y - 1 || zi < 1 || zi >= blockDim.z - 1) {
        return 0.0f;
    }

    float fx = dx - __float2int_ru(dx);
    float fy = dy - __float2int_ru(dy);
    float fz = dz - __float2int_ru(dz);

    return (1.0f - fx)*(1.0f - fy)*(1.0f - fz)*data[zi * blockDim.y * blockDim.x + yi * blockDim.x + xi] +
           (fx)*(1.0f - fy)*(1.0f - fz)*data[zi * blockDim.y * blockDim.x + yi * blockDim.x + xi + 1] +
           (1.0f - fx)*(fy)*(1.0f - fz)*data[zi * blockDim.y * blockDim.x + (yi + 1) * blockDim.x + xi] +
           (fx)*(fy)*(1.0f - fz)*data[zi * blockDim.y * blockDim.x + (yi + 1) * blockDim.x + xi + 1] +
           (1.0f - fx)*(1.0f - fy)*(fz)*data[(zi + 1) * blockDim.y * blockDim.x + yi * blockDim.x + xi] +
           (fx)*(1.0f - fy)*(fz)*data[(zi + 1) * blockDim.y * blockDim.x + yi * blockDim.x + xi + 1] +
           (1.0f - fx)*(fy)*(fz)*data[(zi + 1) * blockDim.y * blockDim.x + (yi + 1) * blockDim.x + xi] +
           (fx)*(fy)*(fz)*data[(zi + 1) * blockDim.y * blockDim.x + (yi + 1) * blockDim.x + xi + 1];
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* w, float* result) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= blockDim.x - 1 || y < 1 || y >= blockDim.y - 1 || z < 1 || z >= blockDim.z - 1) {
        return;
    }

    float du_dx = interpolate(u, x, y, z, 0.5f, 0.0f, 0.0f) -
                  interpolate(u, x, y, z, -0.5f, 0.0f, 0.0f);

    __syncthreads(); // Move this barrier before the write to result

    float dv_dy = interpolate(v, x, y, z, 0.0f, 0.5f, 0.0f) -
                  interpolate(v, x, y, z, 0.0f, -0.5f, 0.0f);

    float dw_dz = interpolate(w, x, y, z, 0.0f, 0.0f, 0.5f) -
                  interpolate(w, x, y, z, 0.0f, 0.0f, -0.5f);

    result[z * blockDim.y * blockDim.x + y * blockDim.x + x] = du_dx + dv_dy + dw_dz;
}
