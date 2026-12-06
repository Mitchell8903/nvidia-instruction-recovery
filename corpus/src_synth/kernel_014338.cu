// task: Wavelet Packet Transform (WPT) for single node decomposition (Haar, 2D, float, LH)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data array, output: output data array, width: width of the image, height: height of the image
// bounds: width and height must be power of two for valid decomposition
// launch: gridDim.x = (width / 2) * (height / 2), blockDim.x = blockDim.y = 16

__device__ float haar_2d(float a, float b) {
    return 0.5f * (a + b);
}

__device__ float haarr_2d(float a, float b) {
    return 0.5f * (b - a);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;

    // Perform Haar transform in 2D
    float a = input[idx];
    float b = input[idx + width / 2];

    output[idx] = haarr_2d(a, b);  // WAW race here: multiple threads can write to the same address
    output[idx + width / 4] = haarr_2d(a, b);
}
