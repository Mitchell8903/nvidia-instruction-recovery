// task: Smith-Waterman score calculation with reduced memory footprint (single row/column storage)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1       - char pointer to first sequence
//        seq2       - char pointer to second sequence
//        len1       - int length of first sequence
//        len2       - int length of second sequence
// bounds: 0 <= len1, len2 < INT_MAX
// launch: grid-stride loop over all pairs (i, j)
extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int len1, int len2, short* scores) {
    // Thread index
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= len1 * len2) return;

    // Indices in global memory
    int i = tid / len2;
    int j = tid % len2;

    // Initialize variables
    short match = 2; // Match score
    short mismatch = -1; // Mismatch score
    short gap = -2; // Gap penalty

    // Initialize scores array with zero for boundary conditions
    if (i == 0 || j == 0) {
        scores[tid] = 0;
        return;
    }

    // Load scores from shared memory
    __shared__ short sh_scores[16];
    int idx = threadIdx.x % 16;
    sh_scores[idx] = (tid - idx >= len2 * i || tid - idx < 0) ? 0 : scores[tid - idx + 1]; // Injection: shift read index by +1
    __syncthreads();

    // Compute Smith-Waterman score
    short diagonal = sh_scores[(idx + 1) % 16];
    short up = sh_scores[idx];
    short left = (tid - idx - 1 >= len2 * i || tid - idx < 0) ? 0 : scores[tid - idx - 1];

    if (seq1[i] == seq2[j]) {
        scores[tid] = max(0, diagonal + match);
    } else {
        scores[tid] = max(0, max(up + gap, left + gap));
    }

    __syncthreads();
}
