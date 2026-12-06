// task: Apply `float` image warping attack and then extract watermark using robust features.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Apply image warping attack
    float x_prime = x + 0.1f; // Simplified example of warping
    float y_prime = y - 0.2f;

    if (x_prime < 0 || x_prime >= width || y_prime < 0 || y_prime >= height) {
        output[idx] = 0.0f; // Out-of-bounds pixels set to zero
    } else {
        const int idx_prime = static_cast<int>(y_prime * width + x_prime);
        output[idx] = input[idx_prime];
    }

    // Extract watermark using robust features (example: simple threshold)
    if (output[idx] > 0.5f) {
        output[idx] = 1.0f; // Watermark detected
    } else {
        output[idx] = 0.0f;
    }
}
