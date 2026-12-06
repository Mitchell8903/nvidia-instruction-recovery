// task: Image Laplacian filter, float, 3D, shared memory for kernel
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data (float*), out: output image data (float*)
// bounds: width > 0, height > 0, depth > 0
// launch: gridDim.x * blockDim.x = width + 2, gridDim.y * blockDim.y = height + 2, gridDim.z = depth

__device__ float laplacian_filter(float* in, int x, int y, int z, int width, int height, int depth) {
    const float kernel[3][3][3] = {
        {{0, -1, 0}, {-1, 4, -1}, {0, -1, 0}},
        {{-1, -1, -1}, {-1, 8, -1}, {-1, -1, -1}},
        {{0, -1, 0}, {-1, 4, -1}, {0, -1, 0}}
    };
    float result = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    result += kernel[dx+1][dy+1][dz+1] * in[(nz*height + ny)*width + nx];
                }
            }
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    const int z = blockIdx.z;

    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        out[(z*height + y)*width + x + 1] = laplacian_filter(in, x, y, z, width, height, depth); // OOB write
    }
}
