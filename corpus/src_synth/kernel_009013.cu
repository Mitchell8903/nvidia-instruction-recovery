// task: Banded Needleman-Wunsch score calculation with `int8` for DNA base scores (packed DNA)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input sequence A, B: input sequence B, L1: length of sequence A, L2: length of sequence B, M: match score, I: insertion/deletion penalty, S: score matrix to store results, H: halfband height
// bounds: L1 <= 32767, L2 <= 32767, 0 < M, 0 < I
// launch: gridDim.x * blockDim.x >= L1, gridDim.y * blockDim.y >= L2 + H

__device__ int8_t packDna(char base) {
    switch (base) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default: return -1; // Error handling for invalid DNA bases
    }
}

__device__ int8_t unpackDna(int8_t packed) {
    switch (packed) {
        case 0: return 'A';
        case 1: return 'C';
        case 2: return 'G';
        case 3: return 'T';
        default: return '\0'; // Error handling for invalid packed DNA values
    }
}

__device__ int scoreMatch(int8_t a, int8_t b, int M) {
    return (a == b) ? M : -M;
}

extern "C" __global__ void kernel_entry(const char* A, const char* B, int L1, int L2, int M, int I, int8_t* S, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= L1 || y > L2 + H) return;

    __shared__ int8_t dp[32][64];
    int offset = ((y - H) / 32) % 2;

    // Initialize shared memory
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int i = 0; i < 32; ++i) {
            dp[i][0] = -1 * I * y;
        }
    }

    __syncthreads();

    int8_t a = (x < L1) ? packDna(A[x]) : -1;
    int8_t b = (y <= L2) ? packDna(B[y]) : -1;

    if (y > H && x == 0) {
        dp[offset][threadIdx.y] = dp[(offset + 1) % 2][threadIdx.y] - I;
    } else if (x > 0 && y <= L2) {
        int matchScore = scoreMatch(a, b, M);
        int diag = dp[(offset + 1) % 2][threadIdx.y - 1] + matchScore;
        int up = dp[(offset + 1) % 2][threadIdx.y] - I;
        int left = dp[offset][threadIdx.y - 1] - I;
        dp[offset][threadIdx.y] = max(max(diag, up), left);
    }

    // Removed __syncthreads() here to introduce WAR race
    if (x < L1 && y <= L2) {
        S[y * L1 + x] = dp[offset][threadIdx.y];
    }
}
