// task: Grayscale Gaussian blur 9x9 (float, shared memory tiling)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, width: image width in pixels, height: image height in pixels
// bounds: src and dst must be allocated with at least width * height floats
// launch: grid size (1, 1) with block size (32, 32)
extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int tile_size = 9;
    __shared__ float sdata[tile_size][tile_size];

    int src_idx = (y - tile_size / 2) * width + x - tile_size / 2;
    for (int i = 0; i < tile_size; ++i) {
        for (int j = 0; j < tile_size; ++j) {
            int idx = src_idx + i * width + j;
            if (idx >= 0 && idx < width * height) {
                sdata[i][j] = src[idx];
            } else {
                sdata[i][j] = 0.0f;
            }
        }
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = -tile_size / 2; i <= tile_size / 2; ++i) {
        for (int j = -tile_size / 2; j <= tile_size / 2; ++j) {
            int idx = y + i, idy = x + j;
            if (idx >= 0 && idx < height && idy >= 0 && idy < width) {
                sum += sdata[i + tile_size / 2][j + tile_size / 2];
            }
        }
    }

    dst[y * width + x] = sum;
}
