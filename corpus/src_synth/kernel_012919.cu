// task: Quantize float vector to int8 vector (scale and offset)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input float vector; out: output int8 vector; scale: quantization scale factor; offset: quantization offset; size: number of elements
// bounds: in and out are valid pointers to device memory; 0 <= i < size for all accesses; scale and offset are constants
// launch: gridDim.x * blockDim.x >= size

__device__ int8_t float_to_int8(float f, float scale, float offset) {
    float scaled = f * scale + offset;
    if (scaled > 127.0f) return 127;
    if (scaled < -128.0f) return -128;
    return static_cast<int8_t>(round(scaled));
}

extern "C" __global__ void kernel_entry(float* in, int8_t* out, float scale, float offset, int size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= size) {  // Out-of-bounds write due to off-by-one error
        out[i] = float_to_int8(in[i], scale, offset);
    }
}
