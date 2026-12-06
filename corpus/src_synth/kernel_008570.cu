// task: Grayscale Prewitt Y filter 3x3 (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image, output: output image, width: width of the image, height: height of the image
// bounds: input and output must be at least 3x3, width and height must be positive
// launch: grid stride loop, block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int offset = y * width + x;
    float sum = 0.0f;

    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx] * ((ky == -1 ? -1 : ky == 1 ? 1 : 0) * (kx == -1 ? -1 : kx == 1 ? 1 : 0));
            }
        }
    }

    output[offset] = sum;
}
