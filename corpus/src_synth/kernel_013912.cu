// task: Float 1D Direct Convolution with shared memory for kernel
// injection_type: safe

#include <cuda_runtime.h>

__device__ float convolve_kernel(const float* input, const float* kernel, int input_size, int kernel_size, int i) {
    float result = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        if (i - k >= 0 && i - k < input_size) {
            result += input[i - k] * kernel[k];
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* input, const float* kernel, float* output, int input_size, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < input_size) {
        float conv_result = convolve_kernel(input, kernel, input_size, kernel_size, idx);
        output[idx] = conv_result;
    }
}
