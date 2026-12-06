// task: Inverse 8x8 integer DCT (post-scaled output, int16 to int8)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input[64] - scaled 8x8 DCT coefficients, float32
// bounds: input size is exactly 64 elements
// launch: gridDim.x * blockDim.x must be at least 64

__device__ int16_t clip(int32_t x) {
    return (x > 127) ? 127 : ((x < -128) ? -128 : x);
}

extern "C" __global__ void kernel_entry(float* input, char* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 64) return;

    int32_t x0 = clip(input[index] * 1759.5);
    output[index] = static_cast<char>(x0);
}
