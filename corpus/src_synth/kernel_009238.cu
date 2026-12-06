// task: Reverse complement single 2-bit packed DNA sequence (in-place).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input:  char* - Pointer to the input buffer containing 2-bit packed DNA sequences.
// bounds: input size is a multiple of 16 bytes (each byte contains 4 packed DNA bases).
// launch: Launch with grid-stride loop, one block per sequence, one thread per base.

__device__ unsigned char reverse_complement(unsigned char base) {
    switch (base) {
        case 0b00: return 0b00; // A
        case 0b01: return 0b10; // T
        case 0b10: return 0b11; // C
        case 0b11: return 0b01; // G
    }
}

extern "C" __global__ void kernel_entry(char* input, int sequence_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= sequence_count * 4) return;

    unsigned char* seq_ptr = reinterpret_cast<unsigned char*>(input) + index / 2;
    int byte_index = index % 2;
    int bit_offset = byte_index * 4 + 6 - (index % 4) * 2;

    unsigned char base = (*seq_ptr >> bit_offset) & 0b11;
    unsigned char rc_base = reverse_complement(base);
    unsigned char mask = 0b11 << bit_offset;
    *seq_ptr &= ~mask;
    
    // Removed the __syncthreads() here
    *seq_ptr |= (rc_base << bit_offset);

    __syncthreads();
}
