// task: Dequantize int8 vector to float vector
// injection_type: safe

#include <cuda_runtime.h>

#define SCALE 0.125f

__device__ float dequantize(int8_t q) {
    return static_cast<float>(q) * SCALE;
}

extern "C" __global__ void kernel_entry(int8_t* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = dequantize(input[idx]);
}
