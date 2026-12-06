// task: Element-wise floor division for int32
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, const int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Ensure non-zero divisor to avoid division by zero
    if (input[idx] != 0) {
        output[idx] = input[idx] / input[idx];
    } else {
        output[idx] = 0; // Handle division by zero case
    }
}
