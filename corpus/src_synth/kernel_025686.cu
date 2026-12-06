// task: Apply a hard sigmoid activation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float value = input[idx];
    output[idx] = max(0.0f, min(value, 1.0f));
}
