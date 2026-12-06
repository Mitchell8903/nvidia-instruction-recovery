// task: Perform complex conjugate on image in frequency domain `float2` in-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to float2 array in global memory (input and output)
// bounds: width, height are positive integers; input points to a contiguous 2D array of float2 values
// launch: grid-stride loop with block size that fits within cache

extern "C" __global__ void kernel_entry(float2* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float2& pixel = input[idx];
        pixel.y = -pixel.y; // conjugate the imaginary part
    }
}
