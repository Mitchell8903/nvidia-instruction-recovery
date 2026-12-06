// task: Compute pairwise identity matrix for a set of aligned sequences (float, percentage identity)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of aligned sequences, dimA - dimensions of A, B - output array of identity matrices, dimB - dimensions of B
// bounds: A is a 2D array with dimensions [seqCount][seqLen], B is a 3D array with dimensions [seqCount][seqCount][seqLen]
// launch: seqCount * seqCount blocks, each block processes one pair of sequences

extern "C" __global__ void kernel_entry(float* A, int dimA, float* B, int dimB) {
    int rowIdx = blockIdx.x;
    int colIdx = blockIdx.y;
    int seqLen = dimA / dimB;

    if (rowIdx >= dimB || colIdx >= dimB) return;

    for (int i = 0; i <= seqLen; ++i) { // Out-of-bounds write here
        B[rowIdx * dimB + colIdx * seqLen + i] = (A[rowIdx * seqLen + i] == A[colIdx * seqLen + i]) ? 1.0f : 0.0f;
    }
}
