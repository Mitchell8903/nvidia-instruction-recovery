// task: Embed `int` watermark into selected 8x8 DCT coefficients using quantization modification.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input 2D array, output: output 2D array, watermark: integer to embed, row: starting row, col: starting column
// bounds: input and output arrays must be at least 8x8 in size, 0 <= row, col < 7
// launch: grid stride loop over blocks of 8x8

__device__ void embed_watermark(int* input, int* output, int watermark, int row, int col) {
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int idx = row * 8 + col + i * 8 + j;
            output[idx] = input[idx] + (watermark >> (7 - (i + j) % 8)) & 1;
        }
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, int watermark, int row, int col) {
    embed_watermark(input, output, watermark, row, col);
}
