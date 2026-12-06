// task: Find first set bit in a bitmap (FFS).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* bitmap - input bitmap array, char size - size of the bitmap in bytes
// bounds: size > 0, bitmap points to valid memory
// launch: grid-stride loop with block size depending on the size

extern "C" __global__ void kernel_entry(int* bitmap, char size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size * 8) return; // Bounds check

    int byte_idx = idx / 8;
    int bit_idx = idx % 8;

    unsigned char byte = __ldg(&bitmap[byte_idx]);
    if (byte == 0) return; // No set bits in this byte

    // Find first set bit in the byte
    unsigned char mask = 1 << bit_idx;
    while ((mask & byte) == 0) {
        mask <<= 1;
        bit_idx++;
    }

    // Store result (index of first set bit)
    bitmap[byte_idx + 1] = byte_idx * 8 + bit_idx; // Out-of-bounds write
}
