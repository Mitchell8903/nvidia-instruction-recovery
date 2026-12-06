// task: Volume deformation using trilinear interpolation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float trilinear_interpolation(float* data, float x, float y, float z) {
    int idx = static_cast<int>(x);
    int idy = static_cast<int>(y);
    int idz = static_cast<int>(z);
    float tx = x - idx;
    float ty = y - idy;
    float tz = z - idz;

    float v0 = data[idz * (idy + 1) * (idx + 1) + idy * (idx + 1) + idx];
    float v1 = data[idz * (idy + 1) * (idx + 1) + idy * (idx + 1) + idx + 1];
    float v2 = data[idz * (idy + 1) * (idx + 1) + idy * (idx + 2) + idx];
    float v3 = data[idz * (idy + 1) * (idx + 1) + idy * (idx + 2) + idx + 1];
    float v4 = data[idz * (idy + 2) * (idx + 1) + idy * (idx + 1) + idx];
    float v5 = data[idz * (idy + 2) * (idx + 1) + idy * (idx + 1) + idx + 1];
    float v6 = data[idz * (idy + 2) * (idx + 1) + idy * (idx + 2) + idx];
    float v7 = data[idz * (idy + 2) * (idx + 1) + idy * (idx + 2) + idx + 1];

    float v01 = v0 * (1 - tx) + v1 * tx;
    float v23 = v2 * (1 - tx) + v3 * tx;
    float v45 = v4 * (1 - tx) + v5 * tx;
    float v67 = v6 * (1 - tx) + v7 * tx;

    float v0123 = v01 * (1 - ty) + v23 * ty;
    float v4567 = v45 * (1 - ty) + v67 * ty;

    return v0123 * (1 - tz) + v4567 * tz;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* volume, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float interpolated_value = trilinear_interpolation(volume, x, y, z);
    output[z * (height * width) + y * width + x] = interpolated_value;
}
