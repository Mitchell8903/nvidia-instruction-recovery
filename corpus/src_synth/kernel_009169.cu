// task: Global alignment for protein sequences, float scores, BLOSUM matrix in constant memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_SEQ_LEN 1024

__constant__ float blosum62[25][25];

__device__ float blosum_score(char a, char b) {
    int ia = a - 'A';
    int ib = b - 'A';
    return blosum62[ia][ib];
}

extern "C" __global__ void kernel_entry(
    const char* seq1, const char* seq2, float* scores, long long len1, long long len2
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1) return;

    float max_score = -999.0f;
    for (long long j = 0; j < len2; ++j) {
        float score = blosum_score(seq1[idx], seq2[j]);
        // Inject WAW data race here
        max_score = score;
    }

    scores[idx] = max_score;
}
