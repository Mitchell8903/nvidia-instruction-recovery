// task: Fused Transform-Quantize for 8x8 integer DCT (int16)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input array of int16, output: output array of int16, size: number of elements to process
// bounds: size is a multiple of 64
// launch: grid-stride loop over elements
extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int32_t size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform 8x8 integer DCT
    int16_t dct[64];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int16_t val = input[idx * 64 + i * 8 + j];
            dct[i * 8 + j] = val;
        }
    }

    // Transform (simply sum as a placeholder)
    int32_t transform = 0;
    for (int i = 0; i < 64; ++i) {
        transform += dct[i];
    }

    // Quantize
    int16_t quantized = static_cast<int16_t>(transform / 10);

    // Write back to output array
    output[idx + 1] = quantized; // Out-of-bounds write here
}
