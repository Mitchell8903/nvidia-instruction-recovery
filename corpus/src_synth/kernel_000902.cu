// task: Batch Normalization inference, int8 input/output, float32 scale/bias.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input data in int8 format
//         out_data: output data to store results in int8 format
//         scale: scaling factor in float format
//         bias: bias term in float format
// bounds: in_data and out_data are of size width*height
// launch: 1D block with blockDim.x threads, gridDim.x blocks

__device__ __forceinline__ float convert_int8_to_float(int8_t value) {
    return static_cast<float>(value) * (1.0f / 127.5f);
}

__device__ __forceinline__ int8_t convert_float_to_int8(float value) {
    return static_cast<int8_t>(value * 127.5f + 127.5f);
}

extern "C" __global__ void kernel_entry(
    const int8_t* in_data,
    int8_t* out_data,
    const float* scale,
    const float* bias,
    long long width,
    long long height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float value_float = convert_int8_to_float(in_data[idx]);
    float normalized_value = (value_float - scale[0]) / bias[0];
    out_data[idx] = convert_float_to_int8(normalized_value);
}
