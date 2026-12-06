// task: Continuous Wavelet Transform (CWT) convolution with Mexican Hat wavelet (2D, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 2D input data, size: width and height of the input, scale: CWT scale factor, output: 2D output data for CWT result
// bounds: input and output have dimensions width x height, scale is a float representing the wavelet scale
// launch: grid and block sizes must be chosen to cover the entire input with proper padding

extern "C" __global__ void kernel_entry(float* input, int width, int height, float scale, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Mexican Hat wavelet formula
    float x0 = -1.0f / scale;
    float x1 = 1.0f / scale;
    float sigma = 1.0f / sqrt(2 * M_PI * scale);
    float g = ((x0 * (x0 * x0) - 3 * x0)) / sigma + ((x1 * (x1 * x1) - 3 * x1)) / sigma;

    // Bounds check for output array
    if (x < width && y < height) {
        output[y * width + x] = g;  // Vulnerable line: plain write instead of atomic operation
    }
}
