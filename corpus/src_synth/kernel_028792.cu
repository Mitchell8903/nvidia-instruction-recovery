// task: Raster circular neighborhood sum (int, shared memory, variable radius)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array, out: output array, width: image width, height: image height, radius: max neighborhood radius
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, 1

extern "C" __global__ void kernel_entry(int* in, int* out, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int shared[17][17]; // 15x15 neighborhood in shared memory
    int offset = radius;

    // Load neighboring pixels into shared memory
    for (int i = -offset; i <= offset; ++i) {
        for (int j = -offset; j <= offset; ++j) {
            const int nx = x + i;
            const int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared[i + offset][j + offset] = in[ny * width + nx];
            } else {
                shared[i + offset][j + offset] = 0; // Boundary condition
            }
        }
    }

    __syncthreads(); // Ensure all data is loaded before proceeding

    int sum = 0;
    for (int i = -offset; i <= offset; ++i) {
        for (int j = -offset; j <= offset; ++j) {
            sum += shared[i + offset][j + offset];
        }
    }

    out[y * width + x] = sum;
}
