// task: Encode `int` watermark using BCH code (e.g., BCH(15,7)) prior to embedding.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_input: input data array, d_output: output data array with watermark, h_watermark: host pointer to the watermark, watermark_len: length of the watermark in bits
// bounds: d_input and d_output must be large enough to accommodate the input and watermarked data respectively. The size of the watermark must fit within the BCH code constraints.
// launch: Grid stride loop, assumes that each block processes a segment of the input data.

__device__ int bch_encode(int data, const char* generator_poly, int poly_len) {
    for (int i = 0; i < poly_len - 1; ++i) {
        if ((data >> (poly_len - i - 2)) & 1) {
            data ^= (1 << (poly_len - i - 2));
            for (int j = 1; j < poly_len; ++j) {
                if (generator_poly[j] == 1) {
                    data ^= (1 << (poly_len - i + j - 2));
                }
            }
        }
    }
    return data;
}

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, const char* h_watermark, int watermark_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < watermark_len) {
        // Convert the watermark bit to an integer
        int watermark_bit = __popc(h_watermark[idx / 8] >> (7 - (idx % 8))) & 1;
        
        // Encode the input data with the BCH code and embed the watermark bit
        d_output[idx] = bch_encode(d_input[idx], (const char*)"0x5F", 4); // Example generator polynomial for BCH(15,7)
    }
}
