// task: Raster morphological opening (binary, 3x3 square kernel)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image (1 bit per pixel), output: output image (1 bit per pixel)
// bounds: input and output images have the same dimensions
// launch: 2D grid with block size (16, 16)
extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        char min_val = 1; // Initialize to the worst case for binary open

        // Iterate over 3x3 kernel
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                const int nx = x + kx;
                const int ny = y + ky;

                // Bounds check
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    min_val &= input[ny * width + nx];
                }
            }
        }

        output[idx] = min_val;
    }
}
