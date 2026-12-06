// task: Tensor element-wise bitwise right arithmetic shift (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int safe_shr(int a, int b) {
    if (b >= 0 && b <= 31) return a >> b;
    return 0; // Undefined behavior for negative or out-of-bounds shift amounts
}

extern "C" __global__ void kernel_entry(const int* input, int* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = safe_shr(input[index], 1);
    }
}
