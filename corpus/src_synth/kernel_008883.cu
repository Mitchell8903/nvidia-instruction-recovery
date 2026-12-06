// task: Needleman-Wunsch score matrix calculation for specific anti-diagonal (float, single pass)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq1: Pointer to the first sequence (char*), len1: Length of the first sequence (int)
// bounds: seq1 points to a valid memory location with length at least len1
// launch: gridDim.x * blockDim.x >= len1, blockDim.x <= 256

__device__ float match_score(char a, char b) {
    return (a == b) ? 1.0f : -1.0f;
}

extern "C" __global__ void kernel_entry(float* score_matrix, const char* seq1, int len1, int gap_penalty) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1) return;

    float max_score = -2.0f * gap_penalty; // Initialize with a low value
    for (int j = 0; j < len1; ++j) {
        float score = (idx == j) ? gap_penalty : match_score(seq1[idx], seq1[j]);
        if (score > max_score) {
            max_score = score;
        }
    }
    // Race condition introduced by removing __syncthreads()
    score_matrix[idx] = max_score; // No synchronization barrier here
}
