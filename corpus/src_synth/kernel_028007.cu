// task: Distortion with custom lookup table in texture memory (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: [input image data]
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int index = y * width + x;
        output_image[index] = input_image[index] * 2.0f; // Example distortion
    }
}
