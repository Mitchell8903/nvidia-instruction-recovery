// task: Depthwise 2D Convolution with float inputs
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input image, filter: convolution kernel, out: output image, width: image width, height: image height, kwidth: kernel width, kheight: kernel height, padding: amount of padding
// bounds: in and out are at least (width + 2 * padding) x (height + 2 * padding) in size, filter is kwidth x kheight
// launch: grid stride loop with block size (16, 16)
extern "C" __global__ void kernel_entry(float* in, float* filter, float* out, int width, int height, int kwidth, int kheight, int padding) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width + 2 * padding && y < height + 2 * padding) {
        float result = 0.0f;
        for (int ky = 0; ky < kheight; ++ky) {
            for (int kx = 0; kx < kwidth; ++kx) {
                const int px = x + kx - padding;
                const int py = y + ky - padding;
                result += in[py * width + px] * filter[ky * kwidth + kx];
            }
        }
        // Removed __syncthreads() to introduce a RAW race
        out[y * (width + 2 * padding) + x] = result; // Read can race with write if multiple threads access the same address
    }
}
