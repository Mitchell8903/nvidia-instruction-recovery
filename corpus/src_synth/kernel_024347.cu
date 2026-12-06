// task: Bilinear 2D image interpolation for uint8 data (scaled float conversion)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input image data [uint8]
// bounds: width, height of input image [int]
//        x, y coordinates of pixel to interpolate [float]
//        output: Pointer to store interpolated value [float]
// launch: 1D grid with block size (1)
extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, float x, float y, float* output) {
    // Convert float coordinates to int indices and fractional parts
    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    float u = x - x0;
    float v = y - y0;

    // Bounds check for input image
    if (x0 < 0 || x0 >= width - 1 || y0 < 0 || y0 >= height - 1) {
        *output = 0.0f; // Return black if out of bounds
        return;
    }

    // Fetch neighboring pixels
    unsigned char p00 = input[y0 * width + x0];
    unsigned char p10 = input[y0 * width + (x0 + 1)];
    unsigned char p01 = input[(y0 + 1) * width + x0];
    unsigned char p11 = input[(y0 + 1) * width + (x0 + 1)];

    // Perform bilinear interpolation
    float q0 = p00 * (1.0f - u) + p10 * u;
    float q1 = p01 * (1.0f - u) + p11 * u;

    if (threadIdx.x % 2 == 0) { // Divergent condition
        __syncthreads();
    }

    *output = q0 * (1.0f - v) + q1 * v;

    // Scale to uint8 range
    *output = fminf(fmaxf(*output, 0.0f), 255.0f);
}
