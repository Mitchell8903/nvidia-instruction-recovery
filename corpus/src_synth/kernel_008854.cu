// task: Calculate Smith-Waterman scores (float, affine gap, BLOSUM62)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a: query sequence, b: database sequence, m: length of query, n: length of database, s: score matrix, i: insertion penalty, d: deletion penalty
// bounds: 0 <= i, d < 1.0, 0 <= s[i][j] < 10.0
// launch: grid-stride loop over m x n

__device__ float blosum62(char a, char b) {
    // BLOSUM62 matrix implementation (simplified version)
    if (a == b) return 5.0f;
    else if ((a == 'A' && b == 'G') || (a == 'G' && b == 'A')) return -1.0f;
    else if ((a == 'A' && b == 'S') || (a == 'S' && b == 'A') ||
             (a == 'A' && b == 'T') || (a == 'T' && b == 'A') ||
             (a == 'G' && b == 'C') || (a == 'C' && b == 'G')) return -3.0f;
    else if ((a == 'D' && b == 'H') || (a == 'H' && b == 'D') ||
             (a == 'D' && b == 'V') || (a == 'V' && b == 'D') ||
             (a == 'G' && b == 'E') || (a == 'E' && b == 'G')) return -2.0f;
    else if ((a == 'A' && b == 'Y') || (a == 'Y' && b == 'A') ||
             (a == 'C' && b == 'R') || (a == 'R' && b == 'C') ||
             (a == 'C' && b == 'M') || (a == 'M' && b == 'C') ||
             (a == 'H' && b == 'Q') || (a == 'Q' && b == 'H')) return -2.0f;
    else if ((a == 'A' && b == 'I') || (a == 'I' && b == 'A') ||
             (a == 'A' && b == 'L') || (a == 'L' && b == 'A') ||
             (a == 'M' && b == 'F') || (a == 'F' && b == 'M')) return -2.0f;
    else if ((a == 'D' && b == 'I') || (a == 'I' && b == 'D') ||
             (a == 'D' && b == 'L') || (a == 'L' && b == 'D') ||
             (a == 'F' && b == 'Y') || (a == 'Y' && b == 'F')) return -2.0f;
    else if ((a == 'R' && b == 'K') || (a == 'K' && b == 'R')) return 5.0f;
    else if ((a == 'I' && b == 'V') || (a == 'V' && b == 'I')) return 4.0f;
    else if ((a == 'Q' && b == 'E') || (a == 'E' && b == 'Q')) return -3.0f;
    else if ((a == 'S' && b == 'N') || (a == 'N' && b == 'S')) return -1.0f;
    else if ((a == 'T' && b == 'W') || (a == 'W' && b == 'T')) return -3.0f;
    else if ((a == 'Y' && b == 'F') || (a == 'F' && b == 'Y')) return 2.0f;
    else return -4.0f;
}

__device__ float max3(float a, float b, float c) {
    return fmaxf(fmaxf(a, b), c);
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, int m, int n, float* s, float i, float d) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    __shared__ float dp[16][16];
    __syncthreads();

    float gapOpen = -5.0f; // Example gap open penalty
    float gapExtend = 0.0f; // Example gap extend penalty

    for (int r = 0; r < 16; ++r) {
        dp[r][0] = gapOpen + r * gapExtend;
    }
    for (int c = 0; c < 16; ++c) {
        dp[0][c] = gapOpen + c * gapExtend;
    }
    __syncthreads();

    if (row == 0 || col == 0) return;

    float matchScore = blosum62(a[row], b[col]);

    for (int r = 1; r <= 15; ++r) {
        dp[r][col] = max3(dp[r-1][col-1] + matchScore, dp[r][col-1] + gapExtend, dp[r-1][col] + gapExtend);
    }
    __syncthreads();

    for (int c = 1; c <= 15; ++c) {
        dp[row][c] = max3(dp[row-1][c-1] + matchScore, dp[row][c-1] + gapExtend, dp[row-1][c] + gapExtend);
    }
    __syncthreads();

    s[(row * n + col)] = dp[15][16]; // Out-of-bounds write
}
