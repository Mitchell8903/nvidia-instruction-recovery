// task: Compute Needleman-Wunsch scores on `short` for larger sequences (protein)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   scoreMatrix[seq1Len * seq2Len]: Scoring matrix for the Needleman-Wunsch algorithm
// bounds: seq1Len <= 1024, seq2Len <= 1024
// launch: gridDim.x = (seq1Len + blockDim.x - 1) / blockDim.x
//         blockDim.x = 32

extern "C" __global__ void kernel_entry(short* scoreMatrix, int seq1Len, int seq2Len) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= seq1Len) return;

    for (int col = 0; col < seq2Len; ++col) {
        short score = 0;
        // Needleman-Wunsch scoring logic here
        // Example: score = matchScore | gapPenalty
        scoreMatrix[row * seq2Len + col] = score;
    }
}
