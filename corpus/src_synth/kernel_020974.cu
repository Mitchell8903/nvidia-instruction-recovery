// task: Tensor element-wise round towards zero
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float round_towards_zero(float value) {
    return (value >= 0) ? floorf(value) : ceilf(value);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write vulnerability
        output[idx] = round_towards_zero(input[idx]);
    }
}
