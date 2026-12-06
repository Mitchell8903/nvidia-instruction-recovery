// task: Fused 8x8 Inverse DCT and uniform scalar dequantization (int to float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: quantized 8x8 block of int values, scale_factor: uniform scalar float dequantization factor
// bounds: input must be a 64-element array (8x8), scale_factor is a single float value
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(int* input, float scale_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        int quantized_value = input[idx];
        // Removed __syncthreads()
        float dequantized_value = static_cast<float>(quantized_value) * scale_factor;
        // Assuming output is a pointer to store the result, which should be passed and handled outside this kernel
        // For example: output[idx] = dequantized_value;
    }
}
