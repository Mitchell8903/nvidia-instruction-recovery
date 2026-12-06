// task: Apply anti-aliasing filter in frequency domain for 2D float2 FFT output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input FFT output, output: output FFT output, width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: grid stride loop, each thread processes one pixel

extern "C" __global__ void kernel_entry(float2* input, float2* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Anti-aliasing filter in frequency domain
    float2& pixel = input[idx];
    float2& output_pixel = output[idx];

    // Simple low-pass filter: attenuate high-frequency components
    const float cutoff = 0.1f;
    float distance = sqrtf(x * x + y * y);
    if (distance / max(width, height) > cutoff) {
        output_pixel.x = pixel.x * 0.5f; // Vulnerable write: out of bounds
        output_pixel.y = pixel.y * 0.5f;
    } else {
        output_pixel = pixel;
    }
}
