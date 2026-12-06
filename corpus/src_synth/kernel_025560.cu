// task: Element-wise inverse (1/x) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float safe_inverse(float x) {
    if (x == 0.0f) return 0.0f; // Avoid division by zero
    return 1.0f / x;
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return; // Bounds check

    output[idx] = safe_inverse(input[idx]);
}
