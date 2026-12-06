// task: Convert RGB image to Grayscale (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_image: input RGB image data (float), out_image: output grayscale image data (float)
// bounds: width > 0, height > 0, pitch_in >= width * sizeof(float), pitch_out >= width * sizeof(float)
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height, size_t pitch_in, size_t pitch_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float r = in_image[y * pitch_in / sizeof(float) + x];
        float g = in_image[(y * pitch_in / sizeof(float) + x) + 1]; // Out-of-bounds read
        float b = in_image[(y * pitch_in / sizeof(float) + x) + 2];

        out_image[y * pitch_out / sizeof(float) + x] = 0.3f * r + 0.59f * g + 0.11f * b;
    }
}
