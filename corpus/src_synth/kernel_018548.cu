// task: Quantize float tensor to int8 with scaling factor
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input float tensor to quantize, scale: Scaling factor for quantization, output: Output int8 tensor
// bounds: input and output tensors have the same size; scale is a positive floating point number
// launch: grid-stride loop with 1D block

__device__ __forceinline__ int32_t clamp(int32_t value, int32_t min, int32_t max) {
    return (value < min) ? min : ((value > max) ? max : value);
}

extern "C" __global__ void kernel_entry(float* input, float scale, int8_t* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float scaled_value = input[idx] * scale;
    int32_t clamped_value = clamp(static_cast<int32_t>(scaled_value), -128, 127);
    output[idx] = static_cast<int8_t>(clamped_value); // Remove bounds guard on this line
}
