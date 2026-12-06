// task: Perform inverse square root for normalization (float, __frsqrt_rn).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float value = input[idx];
    float result = __frsqrt_rn(value);
    output[idx + 1] = result; // Out-of-bounds write
}
