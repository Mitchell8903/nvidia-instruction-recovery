// task: Element-wise sign function for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ float sign(float x) {
    return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change from >= to <= to introduce out-of-bounds read
        output[idx] = sign(input[idx]);
    }
}
