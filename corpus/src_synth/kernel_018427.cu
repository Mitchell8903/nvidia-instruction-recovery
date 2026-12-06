// task: Hard Tanh activation (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float hard_tanh(float x) {
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;
    
    output[idx] = hard_tanh(input[idx]);
}
