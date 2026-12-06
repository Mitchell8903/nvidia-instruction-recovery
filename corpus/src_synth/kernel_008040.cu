// task: Compute 1D horizontal convolution for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data (float), kernel: convolution kernel (float), output: output image data (float)
// bounds: width is the width of the input and output images, kernel_size is the size of the convolution kernel
// launch: grid size is (1, 1, 1) or (width, 1, 1), block size is (1, 1, 1)

__device__ float dotProduct(const float* a, const float* b, int len) {
    float result = 0.0f;
    for (int i = 0; i < len; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* input, const float* kernel, float* output, int width, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= width) {
        return;
    }

    int half_kernel = kernel_size / 2;
    float sum = 0.0f;

    for (int i = -half_kernel; i <= half_kernel; ++i) {
        int idx = x + i;
        // Out-of-bounds read vulnerability
        sum += input[idx + 1] * kernel[half_kernel + i]; // Shift index by +1
    }

    output[x] = sum;
}
