// task: Apply 3x3 Gaussian blur to 16-bit unsigned integer (ushort) image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   imgIn: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop with shared memory

extern "C" __global__ void kernel_entry(ushort* imgIn, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ ushort sharedMem[3][3];

    // Load data into shared memory with padding
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                sharedMem[i + 1][j + 1] = imgIn[sy * width + sx];
            } else {
                sharedMem[i + 1][j + 1] = 0;
            }
        }
    }

    // Remove the synchronization barrier
    // __syncthreads();

    // Apply Gaussian blur
    const float kernel[3][3] = { {1, 2, 1}, {2, 4, 2}, {1, 2, 1} };
    ushort blurredPixel = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            blurredPixel += sharedMem[i + 1][j + 1] * kernel[i + 1][j + 1];
        }
    }

    imgIn[y * width + x] = blurredPixel;
}
