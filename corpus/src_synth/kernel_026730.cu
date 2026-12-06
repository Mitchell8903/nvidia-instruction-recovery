// task: Apply 2D Haar wavelet transform on 32x32 float image (3 levels)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: input 2D array of floats, 32x32 size
// bounds: none
// launch: grid-stride loops, no shared memory used

extern "C" __global__ void kernel_entry(float* input_image) {
    const int width = 32;
    const int height = 32;
    const int level_count = 3;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int level = 0; level < level_count; ++level) {
        int stride = 1 << level;
        int half_stride = stride / 2;

        // Horizontal Haar wavelet transform
        if ((x % stride) < half_stride) {
            float a = input_image[(y * width + x)];
            float b = input_image[(y * width + (x + half_stride))]; // OOB READ here
            input_image[(y * width + x)] = a + b;
            input_image[(y * width + (x + half_stride))] = a - b;
        }

        // Vertical Haar wavelet transform
        if ((y % stride) < half_stride) {
            float a = input_image[(y * width + x)];
            float b = input_image[((y + half_stride) * width + x)]; // OOB READ here
            input_image[(y * width + x)] = a + b;
            input_image[((y + half_stride) * width + x)] = a - b;
        }
    }
}
