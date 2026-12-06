// task: Compute local alignment scores for batch of protein sequences using BLOSUM62.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - pointer to first sequence, b - pointer to second sequence, m - length of first sequence, n - length of second sequence, scores - output array for alignment scores
// bounds: m and n are non-negative integers, a and b point to arrays of at least m and n characters respectively
// launch: grid stride loop, each thread computes one alignment score

__device__ int blosum62(char aa1, char aa2) {
    // BLOSUM62 matrix values for 20 amino acids (simplified example)
    static const int blosum62_matrix[400] = {
        /* ... */
    };
    return blosum62_matrix[(aa1 - 'A') * 20 + (aa2 - 'A')] / 2; // Simplified division by 2 for demonstration
}

extern "C" __global__ void kernel_entry(char* a, char* b, int m, int n, int* scores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n) return;

    int i = idx / n;
    int j = idx % n;

    int score = 0;
    for (int x = 0; x < i && x < j; ++x) {
        if (threadIdx.x % 2 == 0) {
            score += blosum62(a[x], b[j - x]);
        }
    }

    scores[idx] = score;
}
