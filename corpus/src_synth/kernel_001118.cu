// task: Element-wise `atanh` activation (y=0.5 * log((1+x)/(1-x))), float32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_atanh(float x) {
    if (x >= 1.0f) return 2.8867513459481288e+06f; // Overflow value
    if (x <= -1.0f) return -2.8867513459481288e+06f; // Underflow value
    return 0.5f * log((1.0f + x) / (1.0f - x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = safe_atanh(input[idx]);
}
