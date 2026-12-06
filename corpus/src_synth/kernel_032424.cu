// task: Pairwise sequence alignment score calculation (Smith-Waterman, float, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - query sequence, B - database sequence, score - output matrix, match - match score, mismatch - mismatch score, gap_open - gap open penalty, gap_extend - gap extension penalty
// bounds: A and B must be the same length. All scores are float.
// launch: blockIdx.x corresponds to a position in A, blockDim.x corresponds to a position in B
extern "C" __global__ void kernel_entry(const float* A, const float* B, float* score, int len, float match, float mismatch, float gap_open, float gap_extend) {
    const int idx_a = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx_a >= len) return;

    const int len2 = len * len;
    const long long idx_score = (long long)idx_a * len2;

    extern __shared__ float shmem[];
    float* sh_A = shmem;
    float* sh_B = &shmem[len];

    // Load data into shared memory
    if (threadIdx.x < len) {
        sh_A[threadIdx.x] = A[idx_a * len + threadIdx.x];
        sh_B[threadIdx.x] = B[threadIdx.x];
    }
    __syncthreads();

    float max_score = -1.0f;
    for (int i = 0; i < len; ++i) {
        if (i == 0) {
            score[idx_score + i * len2 + i] = sh_A[i]; // WAW race here
        } else {
            const float match_val = (sh_A[i] == sh_B[i]) ? match : mismatch;
            float diag = shmem[(threadIdx.x - 1) * len + i - 1] + match_val;
            float left = shmem[(threadIdx.x - 1) * len + i] - gap_extend;
            float up = shmem[threadIdx.x * len + i - 1] - gap_extend;
            float max_prev = fmaxf(fmaxf(diag, left), up);
            score[idx_score + i * len2 + i] = (max_prev < 0.0f) ? 0.0f : max_prev;
            max_score = fmaxf(max_score, shmem[threadIdx.x * len + i]);
        }
    }

    // Write the result back to global memory
    if (idx_a < len && threadIdx.x == 0) {
        score[idx_score] = max_score;
    }
}
