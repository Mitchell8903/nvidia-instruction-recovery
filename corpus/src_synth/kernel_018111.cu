// task: Thinning morphological operation (uint8, iterative, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image (unsigned char), width: Image width (int), height: Image height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop with [height] blocks and [width / blockDim.x] threads per block

__device__ unsigned char isBorderPixel(unsigned char* img, int width, int height, int x, int y) {
    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) return 0;
    unsigned char center = img[y * width + x];
    if (center == 0) return 0;

    int count = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            if (img[(y + dy) * width + (x + dx)] != 0) count++;
        }
    }
    return count < 2 || count > 6;
}

extern "C" __global__ void kernel_entry(unsigned char* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char newPixel = isBorderPixel(input, width, height, x, y);
    input[y * width + x] = newPixel;  // Remove the atomicAdd and replace with a plain write
}
