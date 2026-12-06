// task: Apply a custom non-linear transformation (float) to simulated values.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - float pointer to the input data
// bounds: input_data points to valid memory for gridDim.x * blockDim.x elements
// launch: one block per element

__device__ float custom_transform(float value) {
    return value * value + 2.0f; // Example transformation
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(gridDim.x * blockDim.x)) { // Change to out-of-bounds read
        output_data[idx] = custom_transform(input_data[idx]);
    }
}
