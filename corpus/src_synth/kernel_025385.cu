// task: Dense layer forward pass with bias add (half)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float half_to_float(char h) {
    return static_cast<float>(h);
}

extern "C" __global__ void kernel_entry(
    const char* input, 
    const char* weights, 
    const char* bias, 
    float* output, 
    int num_inputs, 
    int num_outputs
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_outputs) return;

    float sum = 0.0f;
    for (int i = 0; i <= num_inputs; ++i) { // out-of-bounds write here
        sum += half_to_float(input[i]) * half_to_float(weights[row * num_inputs + i]);
    }
    sum += half_to_float(bias[row]);

    output[row] = sum;
}
