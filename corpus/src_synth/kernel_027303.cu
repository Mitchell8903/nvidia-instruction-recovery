// task: Quantize 8x8 integer DCT coefficients by division and rounding (int, global memory)
// injection_type: waw_data_race

// args:   input_data: Input 8x8 block of integer DCT coefficients
// bounds: input_data points to a valid 64-element array
// launch: grid stride loop with block size (1,1) and grid size (8,8)

#include <cuda_runtime.h>

__device__ int quantize(int coeff, float scale_factor) {
    return static_cast<int>(coeff * scale_factor + 0.5f);
}

extern "C" __global__ void kernel_entry(char* input_data, char* output_data, float scale_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    int coeff = static_cast<int>(input_data[idx]);
    int quantized_coeff = quantize(coeff, scale_factor);

    // Injected WAW data race vulnerability
    output_data[0] = static_cast<char>(quantized_coeff); // Removed conditional guard and replaced with non-atomic write to same address
}
