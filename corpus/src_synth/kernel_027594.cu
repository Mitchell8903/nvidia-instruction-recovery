// task: CABAC decode one bypass symbol (bitstream reader)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bitstream: pointer to input bitstream
// bounds: bitstream points to a valid buffer of length at least 1 byte, with enough bits for one symbol
// launch: grid-stride loop over one block

__device__ int readBit(const char* bitstream, long long& index) {
    const int byteIndex = static_cast<int>(index / 8);
    const int bitIndex = static_cast<int>(index % 8);
    return (bitstream[byteIndex] >> (7 - bitIndex)) & 1;
}

__device__ void incrementIndex(long long& index, int bits) {
    index += bits;
}

extern "C" __global__ void kernel_entry(const char* bitstream, int* symbols, long long startIndex) {
    const int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= blockDim.x) return;

    long long index = startIndex + static_cast<long long>(threadId);
    int symbol = 0;
    // CABAC decode bypass symbol logic here
    // For simplicity, let's assume a bypass symbol is always a single bit
    symbol = readBit(bitstream, index);

    symbols[threadId] = symbol;  // OOB WRITE: this write is out of bounds
}
