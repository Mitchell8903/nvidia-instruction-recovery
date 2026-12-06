// task: Convert RGB image to grayscale (int8, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int index = y * width + x;
        const int8_t* pixel = input + index * 3;
        int8_t r = pixel[0];
        int8_t g = pixel[1];
        int8_t b = pixel[2];

        // Convert RGB to grayscale using luminosity method
        float gray = 0.299f * r + 0.587f * g + 0.114f * b;
        output[index] = static_cast<int8_t>(gray); // WAW race introduced here
    }
}
