// task: Apply 27-point stencil for 3D explicit diffusion of a trace gas (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float apply_stencil(float* data, int x, int y, int z, int width, int height, int depth) {
    float stencil_sum = 0.0f;
    for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
            for (int dz = -3; dz <= 3; ++dz) {
                int nx = x + dx, ny = y + dy, nz = z + dz;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    stencil_sum += data[nz * width * height + ny * width + nx];
                }
            }
        }
    }
    return stencil_sum / 27.0f;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        output[z * width * height + y * width + x] = apply_stencil(input, x, y, z, width, height, depth);
    }
}
