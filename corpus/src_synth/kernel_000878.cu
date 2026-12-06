// task: Hard Sigmoid activation (y = clip(x * scale + offset, 0, 1)), float32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float hard_sigmoid(float x, float scale, float offset) {
    return fmaxf(fminf(x * scale + offset, 1.0f), 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size, float scale, float offset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = hard_sigmoid(input[idx], scale, offset);
    }
}
