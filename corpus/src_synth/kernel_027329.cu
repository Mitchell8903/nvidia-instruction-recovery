// task: Bit-pack variable-length Huffman codes into byte stream (simple, block-level, uint to uchar)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data as unsigned integers, out_bytes: output bytes array, code_lengths: lengths of Huffman codes, code_values: actual Huffman codes
// bounds: in_data is at least length * 4 bytes, out_bytes has at least ceil(length * max_length / 8) bytes, code_lengths and code_values are valid for the same number of elements as in_data
// launch: grid-stride loop, each thread processes one element of in_data

__device__ void bit_pack(unsigned int value, unsigned char* out_bytes, unsigned int* lengths, unsigned int* values, int length) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    unsigned int code_length = lengths[idx];
    unsigned int code_value = values[idx];

    unsigned char* byte_ptr = out_bytes + idx / 8;
    int bit_offset = idx % 8;

    unsigned long long byte_mask = 0xFFFFFFFFFFFFFFFF >> (64 - code_length);
    unsigned long long code_masked = code_value & byte_mask;

    *byte_ptr |= __shfl_sync(0xFFFFFFFF, code_masked << bit_offset, 0);

    if ((bit_offset + code_length) > 8) {
        unsigned char* next_byte_ptr = out_bytes + (idx / 8) + 1;
        *next_byte_ptr |= __shfl_sync(0xFFFFFFFF, code_masked >> (64 - bit_offset), 0);
    }
}

extern "C" __global__ void kernel_entry(unsigned int* in_data, unsigned char* out_bytes, unsigned int* lengths, unsigned int* values, int length) {
    // Inject the race by removing the __syncthreads() that separates write and read
    bit_pack(in_data[blockIdx.x * blockDim.x + threadIdx.x], out_bytes, lengths, values, length);
}
