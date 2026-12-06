// task: Hard Swish activation (y = x * clip(x + 3, 0, 6) / 6), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline float hardswish(float x) {
    return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

extern "C" __global__ void kernel_entry(
    const float* input, float* output,
    int num_elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) { // Change to out-of-bounds write
        output[idx] = hardswish(input[idx]);
    }
}
