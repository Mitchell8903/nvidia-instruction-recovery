// task: Simulate ramp metering control strategies (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    int value = input[idx];
    int clamped_value = clamp(value, 0, 100);
    output[idx] = clamped_value;
}
