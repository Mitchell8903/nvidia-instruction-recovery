// task: Quantize 2D half wavelet coefficients to int16
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input float2 array of wavelet coefficients, out: output int16_t array for quantized coefficients
// bounds: in and out arrays must be at least width*height elements long
// launch: 1D grid-stride loop over all elements

__device__ __forceinline__ int16_t quantize(float val) {
    if (val > 32767.0f)
        return 32767;
    else if (val < -32768.0f)
        return -32768;
    else
        return static_cast<int16_t>(round(val));
}

extern "C" __global__ void kernel_entry(float* in, int16_t* out, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height)
        return;

    out[idx] = quantize(in[idx]);
}
