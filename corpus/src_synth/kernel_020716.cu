// task: 2D Convolution (direct method) with half inputs
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, kernel: convolution kernel, kernel_size: kernel size, output: output image data
// bounds: 0 <= x < width, 0 <= y < height, -kernel_size/2 <= dx <= kernel_size/2, -kernel_size/2 <= dy <= kernel_size/2
// launch: grid stride loop over input and kernel

extern "C" __global__ void kernel_entry(const float* input, int width, int height, const float* kernel, int kernel_size, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int dx = -kernel_size / 2; dx <= kernel_size / 2; ++dx) {
            for (int dy = -kernel_size / 2; dy <= kernel_size / 2; ++dy) {
                int kx = dx + kernel_size / 2;
                int ky = dy + kernel_size / 2;

                if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height) {
                    sum += input[(y + dy) * width + x + dx] * kernel[ky * kernel_size + kx];
                }
            }
        }
        output[y * width + x] = sum;
    }
}
