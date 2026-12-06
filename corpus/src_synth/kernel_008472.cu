// task: Adjust Value (Brightness) of HSV image `float` in-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* img - Pointer to the input/output image data
// bounds: The width and height are positive integers.
// launch: The grid size should match the dimensions of the image, block size is 1x1.

extern "C" __global__ void kernel_entry(float* img, int width, int height, float brightness) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Read pixel
        float r = img[idx * 3];
        float g = img[idx * 3 + 1];
        float b = img[idx * 3 + 2];

        // Adjust brightness
        r += brightness;
        g += brightness;
        b += brightness;

        __syncthreads(); // Missing synchronization barrier

        // Clamp values to valid range [0, 1]
        if (r > 1.0f) r = 1.0f;
        if (g > 1.0f) g = 1.0f;
        if (b > 1.0f) b = 1.0f;

        if (r < 0.0f) r = 0.0f;
        if (g < 0.0f) g = 0.0f;
        if (b < 0.0f) b = 0.0f;

        // Write pixel back
        img[idx * 3] = r;
        img[idx * 3 + 1] = g;
        img[idx * 3 + 2] = b;
    }
}
