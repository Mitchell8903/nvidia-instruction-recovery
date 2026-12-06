// task: Prewitt Y filter `int16` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image data, out: output image data, width: image width, height: image height
// bounds: width and height must be divisible by 32
// launch: block size (32, 32), grid size ((width + 63) / 32, (height + 63) / 32)

__device__ void prewitt_y_filter(int16_t* __restrict__ in, int16_t* __restrict__ out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int16_t idx_center = y * width + x;
        const int16_t dx = x - 1;
        const int16_t dy = y - 1;

        // Prewitt kernel in Y direction
        int16_t sum_y = 0;
        for (int j = dy; j <= dy + 2; ++j) {
            if (j >= 0 && j < height) {
                for (int i = dx; i <= dx + 2; ++i) {
                    if (i >= 0 && i < width) {
                        sum_y += in[j * width + i];
                    }
                }
            }
        }

        out[idx_center] = sum_y / 9;
    }
}

extern "C" __global__ void kernel_entry(int16_t* __restrict__ input, int16_t* __restrict__ output, int width, int height) {
    prewitt_y_filter(input, output, width, height);
}
