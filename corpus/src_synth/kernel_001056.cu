// task: Quantization (float32 to int8) with dynamic range per channel.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input float array, out: output int8 array, scale: scaling factor array, offset: offset array, channels: number of channels
// bounds: in and out arrays are at least (width * height) elements long; scale and offset are at least channels elements long
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y

__device__ __forceinline__ int clamp(int value, int minVal, int maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* in, int8_t* out, float* scale, float* offset, int channels) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;
    const long long idx = blockIdx.y * width + blockIdx.x;

    if (idx >= width * height) return;

    for (int c = 0; c < channels; ++c) {
        float value = in[idx * channels + c];
        float scaled_value = value * scale[c] + offset[c];
        int8_t quantized_value = clamp(static_cast<int>(scaled_value), -128, 127);
        out[idx * channels + c] = static_cast<int8_t>(quantized_value);
    }
}
