// task: High dynamic range (HDR) tone mapping (Reinhard operator) `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output image data, width: Image width, height: Image height
// bounds: width and height must be positive integers
// launch: (width + 31) / 32 * (height + 31) / 32 blocks per grid
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;

        float r = input[idx];
        float g = input[idx + width * height];
        float b = input[idx + 2 * width * height];

        float max_value = fmaxf(fmaxf(r, g), b);
        if (max_value > 1.0f) {
            r /= max_value;
            g /= max_value;
            b /= max_value;
        }

        output[idx] = r * r * r + r; // WAW race
        output[idx] = g * g * g + g; // WAW race
        output[idx] = b * b * b + b; // WAW race
    }
}
