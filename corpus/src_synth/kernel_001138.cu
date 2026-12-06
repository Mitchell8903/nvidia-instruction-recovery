// task: Dequantize (int8 to float32) with asymmetric quantization.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: int8_t* - Pointer to input data, scale: float - Quantization scale, offset: float - Quantization offset
// bounds: None
// launch: grid-stride loop over input elements

__device__ float quantize(int8_t value, float scale, float offset) {
    return (value + 127.0f) * scale + offset;
}

extern "C" __global__ void kernel_entry(const int8_t* input, float* output, float scale, float offset, size_t count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= count) {  // Out-of-bounds read introduced here
        output[idx] = quantize(input[idx], scale, offset);
    }
}
