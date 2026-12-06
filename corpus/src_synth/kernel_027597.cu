// task: Bitstream packing of 32-bit words (cooperative groups for parallel writes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bits_to_pack: input 32-bit words, num_bits: number of bits to pack, packed_output: output packed data
// bounds: bits_to_pack must be aligned by word size, num_bits must not exceed the total bits in packed_output
// launch: gridDim.x * blockDim.x should equal the number of 32-bit words being packed

extern "C" __global__ void kernel_entry(int* bits_to_pack, int num_bits, char* packed_output) {
    int word_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (word_idx >= num_bits / 32) return; // Early exit for out-of-bounds indices

    unsigned int word = bits_to_pack[word_idx];
    int bit_offset = threadIdx.x * __popc(__builtin_clz(word));
    char* output_byte = packed_output + word_idx * 4;

    if (bit_offset >= 32) return; // Early exit for words with no bits to pack

    __syncthreads();

    for (int i = 0; i < 8; ++i) {
        int bit_pos = 7 - i;
        if (bit_offset + bit_pos >= 32) break;
        output_byte[bit_pos / 8] |= ((word >> (bit_offset + bit_pos)) & 1) << (bit_pos % 8);
    }

    __syncthreads();

    // Inject out-of-bounds write
    packed_output[word_idx * 4 + 4] = 0; // Writing to the element one past the allocated range
}
