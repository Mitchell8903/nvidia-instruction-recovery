// task: Decompress a block of Bzip2 compressed data (Huffman decoding part).
// injection_type: safe

#include <cuda_runtime.h>

// args:   comp_data: pointer to compressed data
// bounds: len is positive, comp_data points to valid memory for len bytes
// launch: grid-stride loop over each byte in comp_data

__device__ __forceinline__ unsigned char decode_symbol(const unsigned char* huffman_table, unsigned int code) {
    const unsigned int table_size = 256;
    unsigned int index = 0;

    while (code > 0 && index < table_size) {
        if ((huffman_table[index] & 0x80) != 0) {
            code >>= 1;
            index <<= 1;
        } else {
            return huffman_table[index];
        }
    }

    return 0; // Error or end of data
}

extern "C" __global__ void kernel_entry(const unsigned char* comp_data, unsigned char* decomp_data, const unsigned char* huffman_table, size_t len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        unsigned int code = 0;
        // Assuming each byte in comp_data is a compressed symbol
        decomp_data[idx] = decode_symbol(huffman_table, comp_data[idx]);
    }
}
