// task: Dropout application during forward pass (scale by 1/p)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int size, float p) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    // Apply dropout by scaling with 1/p
    output[idx] = input[idx] / p;
}
