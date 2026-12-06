// task: Compute local range filter for a 2D grayscale image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - Input grayscale image data
//         output: float* - Output filtered image data
//         width: int - Width of the image
//         height: int - Height of the image
// bounds: width > 0, height > 0
// launch: (height/32+1) * ((width + 31)/32), 32

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 32 + threadIdx.y;

    if (x >= width || y >= height) return;

    const int centerX = x - 16;
    const int centerY = y - 16;
    float sum = 0.0f;
    int count = 0;

    for (int i = -15; i <= 15; ++i) {
        for (int j = -15; j <= 15; ++j) {
            const int nx = centerX + i;
            const int ny = centerY + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx]; // Original line
                // sum += input[(ny * width + nx) + 1]; // Injected oob_read vulnerability
                ++count;
            }
        }
    }

    output[y * width + x] = clamp(sum / count, 0.0f, 255.0f);
}
