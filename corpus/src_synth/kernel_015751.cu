// task: Apply a `float` 2D spatial filter using a Gaussian kernel and texture memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,       // Input image data (float)
    float* output,      // Output image data (float)
    const float* filter,// Gaussian kernel data (float)
    int width,          // Width of the input/output images
    int height,         // Height of the input/output images
    int filter_width,   // Width of the Gaussian kernel
    int filter_height   // Height of the Gaussian kernel
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;

    for (int ky = -filter_height / 2; ky <= filter_height / 2; ++ky) {
        for (int kx = -filter_width / 2; kx <= filter_width / 2; ++kx) {
            int fx = x + kx;
            int fy = y + ky;

            if (fx >= width || fy >= height) continue;

            sum += input[fy * width + fx] * filter[(ky + filter_height / 2) * filter_width + (kx + filter_width / 2)];
        }
    }

    // Removed __syncthreads() to introduce WAR data race
    output[y * width + x] = sum;
}
