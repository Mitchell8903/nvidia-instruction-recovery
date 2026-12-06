// task: Extract `int` watermark from `uint8` image blocks using pseudo-random 2D sequence and subtractive detection.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image: input image data, width: image width, height: image height, out_watermark: output watermark data
// bounds: width > 0, height > 0, in_image and out_watermark are sufficiently large to hold the entire image
// launch: (width + 255) / 256, (height + 255) / 256

__device__ int pseudo_random(int x, int y) {
    const int seed = 131;
    return ((x * y + seed) % 49979);
}

extern "C" __global__ void kernel_entry(const unsigned char* in_image, int width, int height, unsigned char* out_watermark) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int index = y * width + x;
    int watermark_value = pseudo_random(x, y);
    out_watermark[index] = 255 - in_image[index]; // WAW data race introduced here
}
