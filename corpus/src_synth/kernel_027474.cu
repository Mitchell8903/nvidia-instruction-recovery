// task: Decompress 8x8 image block using LZW dictionary decoding (simplified, small dictionary in shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: compressed 8x8 block, output: decompressed 8x8 block, dict: shared LZW dictionary
// bounds: input is always an 8x8 block, dict is initialized with a small LZW dictionary
// launch: grid-stride loop over the 64 elements of the block

extern "C" __global__ void kernel_entry(const unsigned char* input, unsigned char* output, const unsigned short* dict) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    unsigned char code = input[idx];
    unsigned short decoded = dict[code];

    if (decoded < 256) { // Directly map to pixel value
        output[idx] = decoded; // Removed __syncthreads() here
    } else { // Decompress from dictionary using prefix coding
        int pos = idx - 1;
        while (pos > 0 && decoded >= 256) {
            unsigned char next_code = input[pos];
            decoded = dict[decoded ^ (next_code << 8)];
            output[idx] |= (output[pos] & 0x3F) << ((idx - pos) * 6);
            pos--;
        }
    }
}
