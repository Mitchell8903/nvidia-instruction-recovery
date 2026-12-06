// task: RGB to Grayscale conversion (float input, float output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r, g, b - input RGB values as floats
// bounds: none
// launch: grid-stride loop

__device__ float rgbToGrayscale(float r, float g, float b) {
    return 0.2989f * r + 0.5870f * g + 0.1140f * b;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float r = input[idx * 3];
        float g = input[idx * 3 + 1];
        float b = input[idx * 3 + 2];

        // Inject WAW data race by replacing atomic operation with a plain write
        output[idx] = rgbToGrayscale(r, g, b); // Remove the atomic prefix here
    }
}
