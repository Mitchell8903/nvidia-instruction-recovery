// task: CEM 3D stencil average (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_read(float* data, long long x, long long y, long long z, int width, int height) {
    if (x >= 0 && x < width && y >= 0 && y < height && z > 0) {
        return data[(z - 1) * width * height + y * width + x];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        float sum = 0.0f;
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    sum += safe_read(input, x + dx, y + dy, z + dz, width, height);
                }
            }
        }
        output[z * width * height + y * width + x] = sum / 27.0f;
    }
}
