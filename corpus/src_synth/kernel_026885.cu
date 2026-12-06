// task: Pack 64-bit dHash from 8x8 binary matrix using a series of unsigned char concatenations for each row
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* dHash, const unsigned char* binaryMatrix) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 8 || col >= 8) return; // Bounds check

    unsigned long long hashRow = 0;
    for (int i = 0; i < 8; ++i) {
        hashRow <<= 1;
        hashRow |= binaryMatrix[(row << 3) + i];
    }

    dHash[row + 1] = (char)(hashRow >> 56); // Out-of-bounds write
}
