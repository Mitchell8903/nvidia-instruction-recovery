// task: Perform 2D Inverse 9/7 Wavelet Transform on Cr plane (float, global memory)
// injection_type: raw_data_race

// args:   input: Pointer to input data in Cr plane, float* output: Pointer to output data, int width: Width of the image, int height: Height of the image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 7) / 8; blockDim.x = 8

#include <cuda_runtime.h>

__device__ void inverse9_7_filter(float* data, int idx, float a0, float a1, float b1) {
    float temp = data[idx];
    data[idx] = (temp * a0 - data[idx + 1] * a1);
    data[idx + 1] = (temp * b1 + data[idx + 1]);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    // Inverse 9/7 wavelet transform
    inverse9_7_filter(input, idx - width, 0.125f, 0.375f, -0.375f);
    inverse9_7_filter(input, idx, 0.4375f, -0.8125f, -0.125f);

    // Bounds check
    if (x > 0) {
        output[idx] = input[idx];
    }
}
