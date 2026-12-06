// task: GELU gradient computation (using approximation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to input data array, output_data: Pointer to output data array, size: Number of elements in the arrays
// bounds: input_data and output_data are non-null pointers, size > 0
// launch: Kernel must be launched with at least one block containing enough threads to cover all elements

__device__ float gelu_grad(float x) {
    return (1.0f + tanh(0.798f * x * (1.0f + 0.044715f * x * x))) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Injection: change '<' to '<='
        output_data[idx] = gelu_grad(input_data[idx]); // Injection: change 'input_data[idx]' to 'input_data[idx + 1]'
    }
}
