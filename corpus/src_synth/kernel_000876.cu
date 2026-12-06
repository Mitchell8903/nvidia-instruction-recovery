// task: GELU activation (y = 0.5 * x * (1 + tanh(sqrt(2/PI) * (x + 0.044715 * x^3)))), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float gelu(float x) {
    const float a = 0.044715f;
    const float b = sqrt(2.f / M_PI);
    return 0.5f * x * (1.f + tanh(b * (x + a * x * x * x)));
}

extern "C" __global__ void kernel_entry(float* in_out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Remove the bounds guard
        in_out[idx] = gelu(in_out[idx]);  // Write out-of-bounds
    }
}
