// task: Compute 64-bit aHash for 256x256 uint8_t image using __ldg for input reads
// injection_type: safe

#include <cuda_runtime.h>

// args:   img: Input image data (uint8_t[256*256])
// bounds: img is a 256x256 array of uint8_t values
// launch: gridDim.x * blockDim.x should be >= 16

__device__ unsigned long long ahash(const unsigned char* img, int x, int y) {
    const int width = 256;
    unsigned long long hash = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int xx = x + i * 32;
            int yy = y + j * 32;
            if (xx >= width || yy >= width) continue;
            hash += __ldg(&img[yy * width + xx]);
        }
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const unsigned char* img, unsigned long long* hashes) {
    const int tile_size = 32;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 8 || y >= 8) return;

    unsigned long long hash = ahash(img, x * tile_size, y * tile_size);
    hashes[(y * 8 + x)] = hash;
}
