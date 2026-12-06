// task: Shift elements of a tensor (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float shift(float value, int shift_amount) {
    return value + static_cast<float>(shift_amount);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, long long size, int shift_amount) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Out-of-bounds write: change "<" to "<="
        output[idx] = shift(input[idx], shift_amount);
    }
}
