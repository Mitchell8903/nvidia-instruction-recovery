// task: Smith-Waterman score calculation with `int8` for packed amino acid sequences (compressed alphabet)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* seq1, int8_t* seq2, int* scores, int len1, int len2, int gap_open, int gap_ext) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ int sh_seq1[32];
    __shared__ int sh_seq2[32];

    if (bid < len1 && idy < len2) {
        sh_seq1[tid] = seq1[bid];
        sh_seq2[tid] = seq2[idy];
    } else {
        sh_seq1[tid] = 0;
        sh_seq2[tid] = 0;
    }
    __syncthreads();

    int max_score = 0;

    for (int i = 0; i < len1; ++i) {
        for (int j = 0; j < len2; ++j) {
            if (bid == i && idy == j) {
                int match = sh_seq1[tid] == sh_seq2[tid];
                int score = match ? 2 : -1;
                scores[bid * len2 + idy + 1] = max_score + score; // oob write
                max_score += gap_ext;
            }
        }
    }

    __syncthreads();
}
