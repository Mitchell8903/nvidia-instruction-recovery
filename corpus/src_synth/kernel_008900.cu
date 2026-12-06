// task: Calculate FASTA diagonals scores (int, simple match/mismatch, DNA)
// injection_type: safe

#include <cuda_runtime.h>

// args:   seq1: input sequence 1 (char*), seq2: input sequence 2 (char*), scores: output scores (int*), len1: length of sequence 1 (int), len2: length of sequence 2 (int)
// bounds: len1 and len2 are non-negative
// launch: grid stride loop, each thread computes a single diagonal score

__device__ int match(char a, char b) {
    return (a == b) ? 1 : -1;
}

extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int* scores, int len1, int len2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1 || idx >= len2 - 1) return;

    int diagonal_score = match(seq1[idx], seq2[idx + 1]);
    scores[idx] = diagonal_score;
}
