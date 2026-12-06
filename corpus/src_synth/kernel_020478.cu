// task: Filter small amplitude values from a tensor, setting them to zero, single precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input tensor, float* 
// bounds: input tensor is of size [n], where n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ void clamp(float &value, float min_value) {
    if (value < min_value) value = min_value;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(n)) return;

    clamp(output[idx], threshold);
}
