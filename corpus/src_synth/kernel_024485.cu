// task: Bilinear 2D image interpolation for uint8 (out-of-place, explicit conversion)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: input image width, height: input image height, x: interpolation x coordinate, y: interpolation y coordinate, output: output pixel value
// bounds: input coordinates must be within the image bounds, output is a single pixel
// launch: 1 thread per pixel to interpolate

extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, float x, float y, unsigned char* output) {
    const int idx = threadIdx.x;
    float u = x - static_cast<float>(idx);
    float v = y;

    if (u < 0.0f || u >= width || v < 0.0f || v >= height) {
        *output = 0; // Out of bounds, set output to black
        return;
    }

    int x1 = static_cast<int>(u);
    int y1 = static_cast<int>(v);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float u1 = 1.0f - (u - static_cast<float>(x1));
    float v1 = 1.0f - (v - static_cast<float>(y1));

    unsigned char c11 = input[y1 * width + x1];
    unsigned char c21 = input[y1 * width + x2];
    unsigned char c12 = input[y2 * width + x1];
    unsigned char c22 = input[y2 * width + x2];

    float interpolated = (c11 * u1 + c21 * (1.0f - u1)) * v1 + 
                        (c12 * u1 + c22 * (1.0f - u1)) * (1.0f - v1);

    // Inject WAW data race by removing the conditional and making the write non-atomic
    output[0] = static_cast<unsigned char>(interpolated);
}
