// task: Compute Gaussian blur 1D horizontal (float32, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input image data, width: Width of the image, kernel: Gaussian kernel data, radius: Radius of the kernel, output: Output blurred image data
// bounds: width > 0, kernel size is odd and within [1, 256], radius < width / 2
// launch: threadsPerBlock = 256, blocksPerGrid = (width + 255) / 256

__device__ float gaussian(float x, float sigma) {
    return exp(-x * x / (2.0f * sigma * sigma)) / (sigma * sqrt(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(const float* input, int width, const float* kernel, int radius, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= width) return;

    float sum = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
        int kernel_idx = k + radius;
        int input_idx = idx + k;
        
        if (input_idx < 0 || input_idx >= width) continue;
        
        sum += input[input_idx] * kernel[kernel_idx];
    }

    output[idx] = sum;
}
