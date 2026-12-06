// task: Simulate `double` gamma correction attack and extract watermark.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input image data as a 2D array of floats, output: Output image data as a 2D array of floats, width: Image width, height: Image height, gamma: Gamma correction factor
// bounds: width > 0, height > 0, gamma > 0.0
// launch: width * height threads
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float gamma) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float pixel = input[idx];

        // Apply gamma correction
        pixel = powf(pixel, 1.0f / gamma);

        __syncthreads(); // Remove this barrier to introduce WAR

        // Extract watermark (simple example: threshold)
        float watermark = (pixel > 0.5f) ? 1.0f : 0.0f;

        output[idx] = watermark;
    }
}
