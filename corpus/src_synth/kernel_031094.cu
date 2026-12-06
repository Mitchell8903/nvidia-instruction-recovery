// task: Convert 2D float image to 8-bit grayscale, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image (input 2D float image), out_image (output 8-bit grayscale image)
// bounds: in_image is width x height, out_image is width x height
// launch: grid-stride loop with width = gridDim.x * blockDim.x and height = blockDim.y

extern "C" __global__ void kernel_entry(float* in_image, unsigned char* out_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;
    float pixel_value = in_image[idx];

    // Clamp pixel value to [0, 1]
    pixel_value = max(0.0f, min(1.0f, pixel_value));

    // Convert to 8-bit grayscale
    unsigned char gray_value = static_cast<unsigned char>(pixel_value * 255);

    out_image[idx] = gray_value; // WAW race here
}
