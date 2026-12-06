// task: Pad 1D tensor with values based on tensor content, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input 1D tensor, output: Output 1D tensor, pad_value: Value to use for padding
// bounds: input and output tensors have the same size
// launch: grid stride loop over elements of the tensor

extern "C" __global__ void kernel_entry(float* input, float* output, float pad_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= static_cast<long long>(sizeof(input) / sizeof(input[0]))) {
        return;
    }

    // WAW data race vulnerability introduced here
    output[idx] = input[idx]; // Removed atomic operation and conditional guard

}
