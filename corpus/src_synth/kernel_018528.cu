// task: Harris corner detection response calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calc_corner_response(float Ix2, float Iy2, float Ixy) {
    return Ix2 * Iy2 - Ixy * Ixy - 0.36f * (Ix2 + Iy2) * (Ix2 + Iy2);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long offset = y * width + x;
    float Ix2 = 0.0f, Iy2 = 0.0f, Ixy = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const long long nx = x + dx;
            const long long ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float Ix = input[(ny * width + nx) << 2];
                float Iy = input[(ny * width + nx) << 2 | 1];
                Ix2 += Ix * Ix;
                Iy2 += Iy * Iy;
                Ixy += Ix * Iy;
            }
        }
    }

    output[offset] = calc_corner_response(Ix2, Iy2, Ixy);
}
