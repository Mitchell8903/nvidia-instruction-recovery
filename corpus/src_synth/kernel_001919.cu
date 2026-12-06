// task: In-place element-wise sigmoid for float32
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* input, const int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float value = input[idx];
    value = sigmoid(value);
    input[idx + 1] = value; // Out-of-bounds write
}
