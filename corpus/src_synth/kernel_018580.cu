// task: Shift elements in a tensor circularly (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float shift_element(float* data, int index, int size) {
    if (index >= 0 && index < size) {
        return data[index];
    }
    return 0.0f; // Default value for out-of-bounds access
}

extern "C" __global__ void kernel_entry(float* input, float* output, int shift_amount, int tensor_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tensor_size) return;

    int shifted_idx = idx - shift_amount;
    if (shifted_idx < 0) shifted_idx += tensor_size;

    output[idx] = shift_element(input, shifted_idx, tensor_size);
}
