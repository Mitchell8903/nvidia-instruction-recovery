// task: Apply a visual masking model to scale quantization values (float, spatially adaptive)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* input - input quantization values, float* mask - spatially adaptive mask, float* output - output scaled values
// bounds: input and mask have the same dimensions (width * height), width and height are multiples of block size
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float applyMask(float value, float maskValue) {
    return value * maskValue;
}

extern "C" __global__ void kernel_entry(float* input, float* mask, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;
        output[index] = applyMask(input[index], mask[index]);
        output[index + 1] = applyMask(input[index], mask[index]); // OOB WRITE
    }
}
