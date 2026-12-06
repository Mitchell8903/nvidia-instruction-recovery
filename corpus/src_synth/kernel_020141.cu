// task: Perform a localized 3D stencil averaging on an int8 grid (image processing for defects)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input int8 grid
// bounds: input is a 3D array with dimensions [width, height, depth]
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height, gridDim.z * blockDim.z == depth
extern "C" __global__ void kernel_entry(const signed char* __restrict__ input, signed char* __restrict__ output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;
    const int depth = gridDim.z * blockDim.z;

    if (x >= width || y >= height || z >= depth) return;

    signed char sum = 0;
    int count = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int nx = x + dx;
                const int ny = y + dy;
                const int nz = z + dz;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    sum += input[nz * width * height + ny * width + nx];
                    ++count;
                }
            }
        }
    }

    // Removed __syncthreads() here
    output[z * width * height + y * width + x] = sum / count;
}
