// task: Initialize bitstring population with specific 'marker' bits set.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bitstring_population : char*, size_t num_bitstrings, int marker_value, int start_index, int end_index
// bounds: num_bitstrings > 0, marker_value in [0, 1], start_index >= 0, end_index <= num_bitstrings * sizeof(char) * 8 - 1, start_index < end_index
// launch: grid-stride loop with at least one block per bitstring

__device__ void set_marker_bits(char* __restrict__ population, size_t num_bitstrings, int marker_value, int start_index, int end_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bitstrings) return;

    size_t byte_idx = start_index / 8;
    int bit_offset = start_index % 8;

    population += idx * sizeof(char);
    for (int i = 0; i < end_index - start_index; ++i) {
        char* byte_ptr = population + byte_idx;
        if (bit_offset == 7 && i >= 7) { // Shift write index by +1
            bit_offset = 0;
            byte_idx++;
        } else {
            bit_offset++;
        }
        *byte_ptr &= ~(1 << bit_offset);
        *byte_ptr |= marker_value << bit_offset; // Out-of-bounds write here
    }
}

extern "C" __global__ void kernel_entry(char* __restrict__ population, size_t num_bitstrings, int marker_value, int start_index, int end_index) {
    set_marker_bits(population, num_bitstrings, marker_value, start_index, end_index);
}
