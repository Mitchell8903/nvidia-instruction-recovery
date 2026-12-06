// task: Lookup int8 embedding, dequantize to float before returning
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ embedding, // quantized embedding data
    float* __restrict__ output,          // dequantized output data
    const float* __restrict__ scale,       // scaling factor for dequantization
    int num_elements                     // number of elements to process
) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(num_elements)) { // Introduce out-of-bounds write by removing the check
        output[index] = embedding[index] * scale[0];
    }
}
