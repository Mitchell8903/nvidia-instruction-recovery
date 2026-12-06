// task: Gradient-based cost (half, Prewitt operator, L1 norm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: gradient magnitude, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop, max threads per block 16x16

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Prewitt operator kernels
        short gx[3] = {-1, 0, 1};
        short gy[3] = {-1, -1, -1};

        char sum_gx = 0;
        char sum_gy = 0;

        for (int i = -1; i <= 1; ++i) {
            if (y + i >= 0 && y + i < height) {
                for (int j = -1; j <= 1; ++j) {
                    if (x + j >= 0 && x + j < width) {
                        sum_gx += input[(y + i) * width + (x + j)] * gx[j + 1];
                        sum_gy += input[(y + i) * width + (x + j)] * gy[i + 1];
                    }
                }
            }
        }

        // Inject WAW data race
        output[y * width + x] = abs(sum_gx) + abs(sum_gy);
    }
}
