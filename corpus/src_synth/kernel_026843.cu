// task: Batched 2D Haar wavelet transform on 32x32 float images, storing LL coefficients only in global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input data, output: Pointer to output data, width: Width of image, height: Height of image
// bounds: width and height are multiples of 2^k for k >= 0
// launch: gridDim.x * blockDim.x = width / 2, gridDim.y * blockDim.y = height / 2

__device__ float haar_transform_1D(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    // Load data
    long long index = static_cast<long long>(y) * width + x;
    float a = input[index];
    float b = input[index + width / 2];

    // Apply Haar transform
    float ll = haar_transform_1D(a, b);

    // Store result (WAW data race)
    output[y * (width / 2) + x] = ll;
}
