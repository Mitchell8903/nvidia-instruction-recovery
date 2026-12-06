// task: Gradient for element-wise square root for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sqrt_gradient(float value) {
    return 0.5f / sqrtf(value);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Injected WAW data race vulnerability
    atomicExch(&output[idx], sqrt_gradient(input[idx]));
}
