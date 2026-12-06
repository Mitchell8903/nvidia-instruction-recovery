// task: Compute edge detection attribute using Prewitt operator 2D, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data (float), width: image width (int), height: image height (int)
// bounds: width > 0, height > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum_x = 0.0f;
    float sum_y = 0.0f;

    // Prewitt operator
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                float value = input[ny * width + nx];
                sum_x += value * ((i == 0 ? 0 : i) * (j == -1 ? -1 : j));
                sum_y += value * ((i == 0 ? 0 : i) * (j == 1 ? 1 : j));
            }
        }
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    input[y * width + x] = sqrtf(sum_x * sum_x + sum_y * sum_y);
}
