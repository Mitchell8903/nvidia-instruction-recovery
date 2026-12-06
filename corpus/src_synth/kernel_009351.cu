// task: Calculate pairwise identity matrix for protein sequences, `float` output.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1: input sequence 1
//         len1: length of sequence 1
//         seq2: input sequence 2
//         len2: length of sequence 2
//         output: output matrix to store identity scores
// bounds: len1 > 0, len2 > 0
// launch: grid-stride loop over sequences
extern "C" __global__ void kernel_entry(const char* seq1, int len1, const char* seq2, int len2, float* output) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < len1 && col < len2) {
        float score = 0.0f;
        for (int i = 0; i <= len1; ++i) { // Introduce out-of-bounds read
            if (seq1[i] == seq2[col]) {
                score += 1.0f;
            }
        }
        output[row * len2 + col] = score;
    }
}
