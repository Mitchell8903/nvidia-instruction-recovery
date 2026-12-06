// task: Decompress a block of Gzip compressed data (LZ77 decompression part).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   compressedData: pointer to compressed data, outBuffer: pointer to output buffer, compressedSize: size of compressed data in bytes, outSize: size of output buffer in bytes
// bounds: compressedData points to valid memory, outBuffer has sufficient space for decompressed data
// launch: grid and block sizes should be chosen such that the total number of threads covers all compressed data without overflow

extern "C" __global__ void kernel_entry(char* compressedData, char* outBuffer, int compressedSize, int outSize) {
    // Implement LZ77 decompression logic here
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < compressedSize) {
        outBuffer[i + 1] = compressedData[i];  // Out-of-bounds write vulnerability
    }
}
