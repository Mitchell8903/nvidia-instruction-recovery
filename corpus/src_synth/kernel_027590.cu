// task: Huffman decode bitstream to int16 symbols (bit-by-bit parsing)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char *bitstream, int16_t *output, int bitstream_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= bitstream_size / 2) return; // Each output symbol is represented by two bits

    int16_t symbol = 0;
    for (int i = 0; i < 2; ++i) {
        const char byte = bitstream[tid * 2 + i]; // OOB read here: tid * 2 + i might exceed bitstream_size
        if ((byte & 0x80) != 0) symbol |= 1 << (1 - i);
        else symbol &= ~(1 << (1 - i));
    }
    output[tid] = symbol;
}
