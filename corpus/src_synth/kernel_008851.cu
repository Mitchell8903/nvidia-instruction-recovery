// task: Compute Needleman-Wunsch score matrix (int, linear gap, DNA identity)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: query DNA sequence, B: reference DNA sequence, M: size of A, N: size of B, S: substitution matrix, G: gap penalty
// bounds: 0 <= i < M, 0 <= j < N
// launch: grid stride loop

__device__ int get_score(int a, int b, const int* S) {
    return S[a * 4 + b];
}

extern "C" __global__ void kernel_entry(const char* A, const char* B, int M, int N, const int* S, int G, float* D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    if (i == 0 && j == 0) {
        D[idx] = 0;
    } else if (i == 0) {
        D[idx] = -j * G;
    } else if (j == 0) {
        D[idx] = -i * G;
    } else {
        int score_match = D[(i - 1) * N + j - 1] + get_score(A[i - 1] - 'A', B[j - 1] - 'A', S); // OOB READ HERE
        int score_del_A = D[(i - 1) * N + j] - G;
        int score_ins_B = D[i * N + j - 1] - G;

        D[idx] = max(score_match, max(score_del_A, score_ins_B));
    }
}
