// task: Dequantize `int8` point intensities to `float` (int8_t to float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input int8 data, dst: output float data, scale_factor: quantization factor
// bounds: src and dst must be at least gridDim.x * blockDim.x elements long
// launch: 1D launch with equal number of blocks and threads

__device__ inline float dequantize(int8_t value, float scale_factor) {
    return static_cast<float>(value) * scale_factor;
}

extern "C" __global__ void kernel_entry(const int8_t* src, float* dst, float scale_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    dst[idx] = dequantize(src[idx], scale_factor);
}
