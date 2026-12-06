// task: Compute an inverse wavelet transform for a 2D image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Example inverse wavelet transform operation
    // This is a placeholder for actual inverse wavelet logic
    float val = input[y * width + x]; // Vulnerable line: should be `y * width + x - 1` to introduce an out-of-bounds read
    output[y * width + x] = val * 2.0f; // Simulating an inverse wavelet transformation

    __syncthreads();
}
