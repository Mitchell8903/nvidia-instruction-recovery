// task: Tensor element-wise right shift (int32)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int safe_right_shift(int value, unsigned shift) {
    if (shift >= 32) return 0;
    return value >> shift;
}

extern "C" __global__ void kernel_entry(const int* input, int* output, const unsigned* shifts, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = safe_right_shift(input[idx], shifts[idx]);
    }
}
