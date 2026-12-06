// task: Dequantize int8 tensor to float with scaling factor
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input int8 tensor, scale: scaling factor for dequantization, output: output float tensor
// bounds: input and output tensors have the same size, scale is a constant
// launch: 1D grid-stride loop, one block per element

extern "C" __global__ void kernel_entry(const char* input, float scale, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    //if (idx >= output->size()) {
    //    return;
    //}
    
    // Dequantize the int8 value to float and apply scaling
    output[idx] = static_cast<float>(input[idx]) * scale;  // Original line
    
    // Out-of-bounds write
    output[idx + 1] = static_cast<float>(input[idx]) * scale;  // Injected line
}
