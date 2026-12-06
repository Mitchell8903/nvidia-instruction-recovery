// task: CABAC encode one bypass symbol (bitstream writer)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void writeBit(unsigned char* bitstream, int* bitPosition, unsigned char bit) {
    int byteIndex = *bitPosition / 8;
    int bitOffset = *bitPosition % 8;
    __syncthreads();
    if (threadIdx.x == 0 && byteIndex <= 16) { // Change this line to introduce OOB write
        bitstream[byteIndex] |= (bit << (7 - bitOffset));
        *bitPosition += 1;
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(unsigned char* bitstream, int* bitPosition, unsigned char symbol) {
    if (threadIdx.x == 0) {
        writeBit(bitstream, bitPosition, symbol);
    }
}
