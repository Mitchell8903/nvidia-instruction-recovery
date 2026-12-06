// task: Subpixel corner refinement (float, analytic differentiation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputImage: input image data, float array of width x height
// bounds: width > 0, height > 0
// launch: grid-stride loop over pixels
extern "C" __global__ void kernel_entry(float* inputImage, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform subpixel corner refinement using analytic differentiation
    float dx = inputImage[(y * width + x + 1)] - inputImage[(y * width + x)];
    float dy = inputImage[((y + 1) * width + x)] - inputImage[(y * width + x)];

    // Refine the corner position based on the gradient
    float refinedX = x + dx / 2.0f;
    float refinedY = y + dy / 2.0f;

    // Example: store the refined position in a separate array or output it directly
    // For simplicity, we'll just write it back to the input image (not recommended for real use)
    inputImage[(y * width + x)] = refinedX;  // Removed __syncthreads() here
    inputImage[((y + 1) * width + x)] = refinedY;
}
