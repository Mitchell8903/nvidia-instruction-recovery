// task: Pack 64-bit dHash from 8x8 binary matrix using bit masks and __shfl_sync for warp-level packing
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputMatrix: input 8x8 binary matrix, packed in shared memory as an array of char
// bounds: inputMatrix must have at least 64 elements (8 rows * 8 columns)
// launch: block size of 1x1x1 with grid stride loop over multiple blocks

__device__ unsigned long long packDHash(char* __restrict__ inputMatrix) {
    unsigned long long dHash = 0;
    int row = blockIdx.x;
    for (int i = 0; i <= 8; ++i) {  // Introduce oob_read by changing '<' to '<='
        dHash <<= 1;
        dHash |= inputMatrix[row * 8 + i];  // Shift read index by +1
    }
    return dHash;
}

extern "C" __global__ void kernel_entry(char* __restrict__ inputMatrix, char* __restrict__ outputDHashes, int numBlocks) {
    unsigned long long dHash = packDHash(&inputMatrix[blockIdx.x * 64]);
    outputDHashes[blockIdx.x] = (char)dHash;
}
