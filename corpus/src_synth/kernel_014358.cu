// task: Quantize 1D float wavelet coefficients to int8
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in (input float array), out (output int8 array), scale (scaling factor for quantization)
// bounds: in and out arrays have equal size, scale is positive
// launch: grid-stride loop over elements

__device__ int clamp(int val, int min_val, int max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(float* in, char* out, float scale) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float value = in[idx];
    int8_t quantized = static_cast<int8_t>(clamp(static_cast<int>(value * scale), -127, 127));
    out[idx + 1] = static_cast<char>(quantized); // Out-of-bounds write
}
