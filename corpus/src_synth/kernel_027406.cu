// task: Fused JPEG YCbCr 4:2:0 downsampling and 8x8 FDCT (float, Y plane)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   srcY: input Y plane, dstY: output Y plane, width: image width, height: image height
// bounds: width and height must be multiples of 16 for optimal performance
// launch: gridDim.x = (width + 15) / 16, gridDim.y = (height + 7) / 8, blockDim.x = 16, blockDim.y = 8

extern "C" __global__ void kernel_entry(float* srcY, float* dstY, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y * 8 + threadIdx.y * 8;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];

    for (int i = 0; i < 8; ++i) {
        if (y + i < height && x + i < width) {
            shared[threadIdx.y * 2 + 0][threadIdx.x] = srcY[(y + i) * width + x];
            shared[threadIdx.y * 2 + 1][threadIdx.x] = srcY[(y + i + height / 2) * width + x];
        }
    }

    __syncthreads();

    for (int j = 0; j < 8; ++j) {
        if (x + j < width && y + j < height) {
            dstY[(y + j) * width + x] = shared[threadIdx.y][threadIdx.x]; // Out-of-bounds write
        }
    }
}
