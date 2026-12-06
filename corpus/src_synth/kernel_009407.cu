// task: Compute Needleman-Wunsch scores for protein sequence global alignment.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - protein sequence 1, B - protein sequence 2, M - length of A, N - length of B, score_matrix - pre-allocated memory for scores
// bounds: M and N must be positive integers. score_matrix must be allocated to hold M*N elements.
// launch: Launch with gridDim.x * blockDim.x >= M and gridDim.y * blockDim.y >= N
extern "C" __global__ void kernel_entry(const char* A, const char* B, int M, int N, float* score_matrix) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= M || j >= N) {
        return;
    }

    float match_score = (A[i] == B[j]) ? 1.0f : -1.0f;
    float max_val = -2.0f; // Initialize to a very small number

    // Grid-stride loop for dynamic programming
    for (long long k = 0; k < M * N; k += blockDim.x * gridDim.x * blockDim.y * gridDim.y) {
        int ii = i + k / N;
        int jj = j + k % N;

        if (ii >= M || jj >= N) {
            continue;
        }

        float up = score_matrix[(ii - 1) * N + jj] - 2.0f; // Penalty for gap
        float left = score_matrix[ii * N + (jj - 1)] - 2.0f; // Penalty for gap
        float diag = score_matrix[(ii - 1) * N + (jj - 1)] + match_score;

        max_val = fmaxf(max_val, up);
        max_val = fmaxf(max_val, left);
        max_val = fmaxf(max_val, diag);
    }

    score_matrix[i * N + j] = max_val;
}
