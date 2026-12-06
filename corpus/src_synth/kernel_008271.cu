// task: Scale pixel values to new range [0, 1] `float` in-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input (input image data), output (output image data), minVal (minimum value of input pixels), maxVal (maximum value of input pixels)
// bounds: input and output have the same dimensions, minVal <= maxVal
// launch: grid-stride loop over each pixel

__device__ float scale(float value, float minVal, float maxVal) {
    return (value - minVal) / (maxVal - minVal);
}

extern "C" __global__ void kernel_entry(float* input, float* output, float minVal, float maxVal) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (index >= gridDim.x * blockDim.x) return;
    
    // Scale pixel value and store in output
    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
    output[index] = scale(input[index], minVal, maxVal);
}
