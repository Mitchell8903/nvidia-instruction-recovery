// task: Prewitt X filter `int16` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width (image width in pixels), height (image height in pixels)
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16 * (height + 15) / 16, (16, 16)

extern "C" __global__ void kernel_entry(int16_t* src, int16_t* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    __shared__ int16_t s_src[3][3];

    // Load neighboring pixels into shared memory
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int px = x + dx;
            const int py = y + dy;

            if (px >= 0 && px < width && py >= 0 && py < height) {
                s_src[dy + 1][dx + 1] = src[py * width + px];
            } else {
                s_src[dy + 1][dx + 1] = 0; // Boundary condition
            }
        }
    }

    int16_t gx = (s_src[1][2] - s_src[1][0]) +
                  (s_src[2][2] - s_src[2][0]);

    __syncthreads();

    dst[idx] = gx;
}
