// task: Interpolate 3D float LUT using trilinear interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* lut, float* input, float* output, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float fx = input[0];
    float fy = input[1];
    float fz = input[2];

    int x1, x2, y1, y2, z1, z2;
    float px, py, pz;

    if (fx < 0.5f) {
        x1 = x - 1; x2 = x; px = 1.0f + fx;
    } else {
        x1 = x; x2 = x + 1; px = fx - 1.0f;
    }

    if (fy < 0.5f) {
        y1 = y - 1; y2 = y; py = 1.0f + fy;
    } else {
        y1 = y; y2 = y + 1; py = fy - 1.0f;
    }

    if (fz < 0.5f) {
        z1 = z - 1; z2 = z; pz = 1.0f + fz;
    } else {
        z1 = z; z2 = z + 1; pz = fz - 1.0f;
    }

    if (x1 < 0) x1 = 0; if (x1 >= width - 1) x1 = width - 2;
    if (y1 < 0) y1 = 0; if (y1 >= height - 1) y1 = height - 2;
    if (z1 < 0) z1 = 0; if (z1 >= depth - 1) z1 = depth - 2;

    float val = 
        lut[(x1 * height + y1) * depth + z1] * px * py * pz +
        lut[(x2 * height + y1) * depth + z1] * (1.0f - px) * py * pz +
        lut[(x1 * height + y2) * depth + z1] * px * (1.0f - py) * pz +
        lut[(x2 * height + y2) * depth + z1] * (1.0f - px) * (1.0f - py) * pz +
        lut[(x1 * height + y1) * depth + z2] * px * py * (1.0f - pz) +
        lut[(x2 * height + y1) * depth + z2] * (1.0f - px) * py * (1.0f - pz) +
        lut[(x1 * height + y2) * depth + z2] * px * (1.0f - py) * (1.0f - pz) +
        lut[(x2 * height + y2) * depth + z2] * (1.0f - px) * (1.0f - py) * (1.0f - pz);

    __syncthreads(); // Introduce divergence here

    output[0] = val;
}
