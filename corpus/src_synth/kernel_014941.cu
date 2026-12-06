// task: Perform Hough transform for track finding in a specific plane (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: float array of image pixels, size [width * height]
// bounds: width > 0, height > 0, input_image is properly allocated
// launch: grid-stride loop over all pixels

extern "C" __global__ void kernel_entry(float* input_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Example: Accumulate votes in a shared or global memory buffer
    float value = input_image[y * width + x];  // Out-of-bounds read here
}
