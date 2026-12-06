// task: Generate 256-bit dHash by comparing pixels with their neighbors in a Hilbert curve pattern on a 33x32 float image
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned char compare_pixels(const float* img, int x, int y, int width) {
    if (x >= width - 1 || y >= 32) return 0;
    return img[y * width + x] > img[y * width + x + 1];
}

extern "C" __global__ void kernel_entry(const float* img, unsigned char* dhash, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32 * width / 4) return;

    int row = idx / 8;
    int col = (idx % 8) * 4;
    unsigned char pixel = compare_pixels(img, col, row, width);
    pixel |= compare_pixels(img, col + 1, row, width) << 1;
    pixel |= compare_pixels(img, col + 2, row, width) << 2;
    pixel |= compare_pixels(img, col + 3, row, width) << 3;

    int dhash_idx = idx / 8;
    dhash[dhash_idx] = pixel; // OOB WRITE: change to `dhash[dhash_idx + 1]`
}
