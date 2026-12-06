// task: Perform a 2D image morphology operation (int, erosion or dilation, neighborhood check)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: image width, height: image height, kernel: erosion/dilation kernel, radius: kernel radius
// bounds: width > 0, height > 0, radius >= 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height, const int* kernel, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int value = 0;
        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                int nx = x + kx;
                int ny = y + ky;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    value += input[ny * width + nx];
                }
            }
        }

        output[y * width + x] = value;
    }
}
