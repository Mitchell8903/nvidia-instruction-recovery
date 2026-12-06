// task: Gradient for element-wise SiLU for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float silu_backward(float x, float grad) {
    return grad * (1.0f + x * (1.0f - tanh(x)));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Changed from < to <=
        output[idx] = silu_backward(input[idx], 1.0f);
    }
}
