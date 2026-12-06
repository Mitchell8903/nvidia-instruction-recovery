// task: Refine object boundaries using morphological opening and closing with different kernel sizes
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), width, height, opening_kernel_size, closing_kernel_size
// bounds: src and dst must have the same dimensions
// launch: grid stride loop with bounds check for 2D array access

extern "C" __global__ void kernel_entry(char* src, char* dst, int width, int height, int opening_kernel_size, int closing_kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum_opening = 0;
        for (int kx = -opening_kernel_size; kx <= opening_kernel_size; ++kx) {
            for (int ky = -opening_kernel_size; ky <= opening_kernel_size; ++ky) {
                int nx = x + kx;
                int ny = y + ky;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum_opening += src[ny * width + nx];
                }
            }
        }

        // Removed __syncthreads()

        int sum_closing = 0;
        for (int kx = -closing_kernel_size; kx <= closing_kernel_size; ++kx) {
            for (int ky = -closing_kernel_size; ky <= closing_kernel_size; ++ky) {
                int nx = x + kx;
                int ny = y + ky;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum_closing += src[ny * width + nx];
                }
            }
        }

        dst[y * width + x] = (sum_opening > 0 && sum_closing > 0) ? 1 : 0;
    }
}
