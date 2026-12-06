// task: Raster 3x3 Canny edge detection (float, gradient magnitude)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image, width: width of the input image, height: height of the input image, output: output image
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 255) / 256, (height + 19) / 20

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Define the Sobel kernels
        float Gx[3][3] = {{-1.0f, 0.0f, 1.0f}, {-2.0f, 0.0f, 2.0f}, {-1.0f, 0.0f, 1.0f}};
        float Gy[3][3] = {{-1.0f, -2.0f, -1.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 2.0f, 1.0f}};

        float gx = 0.0f;
        float gy = 0.0f;

        // Compute the gradient using the Sobel kernels
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int px = x + i;
                int py = y + j;
                if (px >= 0 && px < width && py >= 0 && py < height) {
                    gx += input[(py * width) + px] * Gx[i + 1][j + 1];
                    gy += input[(py * width) + px] * Gy[i + 1][j + 1];
                }
            }
        }

        // Compute the magnitude of the gradient
        float gmag = sqrtf(gx * gx + gy * gy);

        // Assign the gradient magnitude to the output image (WAW race injected)
        output[(y * width) + x] = threadIdx.x; // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
    }
}
