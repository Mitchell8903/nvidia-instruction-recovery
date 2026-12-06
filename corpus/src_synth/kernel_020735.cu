// task: Tanh gradient computation (dL/dx = dL/dy * (1 - y^2))
// injection_type: safe

#include <cuda_runtime.h>

// args:   output: float*, input: const float*, length: int, scale: float
// bounds: length > 0, output and input point to valid memory of at least length elements
// launch: grid-stride loop, block size up to 256

__device__ float tanh_gradient(float y) {
    return (1.0f - y * y);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int length, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        output[idx] = tanh_gradient(input[idx]) * scale;
    }
}
