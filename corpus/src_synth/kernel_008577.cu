// task: RGB Edge detection using Canny (gradient magnitude, float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float gx = 0.0f;
        float gy = 0.0f;

        // Sobel operator for gradient calculation
        if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
            gx = 
                input[(y - 1) * width + (x - 1)] +
                2 * input[y * width + (x - 1)] +
                input[(y + 1) * width + (x - 1)] -
                input[(y - 1) * width + (x + 1)] -
                2 * input[y * width + (x + 1)] -
                input[(y + 1) * width + (x + 1)];

            gy = 
                input[(y - 1) * width + x] +
                2 * input[(y - 1) * width + (x + 1)] +
                input[(y - 1) * width + (x + 2)] -
                input[(y + 1) * width + x] -
                2 * input[(y + 1) * width + (x + 1)] -
                input[(y + 1) * width + (x + 2)];
        }

        // Gradient magnitude
        float gradient_magnitude = sqrtf(gx * gx + gy * gy);

        output[y * width + x] = gradient_magnitude;
    }
}
