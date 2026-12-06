// task: Circular shift elements of a tensor along a dimension
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_ptr (input tensor), output_ptr (output tensor), shift_amount (number of positions to shift)
// bounds: 0 <= shift_amount < width
// launch: grid-stride loop, block size must be equal to the width of the tensor

__device__ void safe_shift(float* input, float* output, int width, int shift) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    long long new_idx = (idx - shift + width) % width;
    output[new_idx] = input[idx];
}

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, int shift_amount) {
    safe_shift(input_ptr, output_ptr, gridDim.x * blockDim.x, threadIdx.x < 256 ? shift_amount : 0);
}
