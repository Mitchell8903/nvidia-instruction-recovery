// task: Reshape 1D vector to multi-dimensional tensor, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input (input vector), output (output tensor), in_shape (shape of the input vector as a flat array), out_shape (shape of the output tensor as a flat array)
// bounds: input and output arrays must be valid pointers; in_shape and out_shape must have at least one element each
// launch: grid size should match the number of elements in the input vector, block size can be any value

extern "C" __global__ void kernel_entry(float* input, float* output, int* in_shape, int* out_shape) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *in_shape) return;

    // Calculate the multi-dimensional index for the input
    long long in_idx = 0;
    for (int i = 0; i < sizeof(in_shape) / sizeof(int); ++i) {
        in_idx *= in_shape[i];
        in_idx += idx % in_shape[i];
        idx /= in_shape[i];
    }

    // Calculate the multi-dimensional index for the output
    long long out_idx = 0;
    for (int i = 0; i < sizeof(out_shape) / sizeof(int); ++i) {
        out_idx *= out_shape[i];
        out_idx += idx % out_shape[i];
        idx /= out_shape[i];
    }

    // Copy the value from input to output
    output[out_idx + 1] = input[in_idx]; // Out-of-bounds write vulnerability
}
