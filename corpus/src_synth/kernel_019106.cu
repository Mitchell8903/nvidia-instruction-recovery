// task: Compute Laplacian of Gaussian (LoG) filter (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: width and height must be multiples of 16
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16, gridDim.y = (height + 15) / 16, blockDim.y = 16

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height, float sigma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float sum = 0.0f;

        for (int j = -2; j <= 2; ++j) {
            for (int i = -2; i <= 2; ++i) {
                int px = x + i;
                int py = y + j;

                if (px >= 0 && px < width && py >= 0 && py < height) {
                    float dx = x - px;
                    float dy = y - py;
                    float distance = sqrtf(dx * dx + dy * dy);
                    float value = input[py * width + px];
                    sum += value * (1.0f / (2.0f * M_PI * sigma * sigma)) * (-distance / (sigma * sigma)) * expf(-(distance * distance) / (2.0f * sigma * sigma));
                }
            }
        }

        output[idx] = sum;
    }
}
