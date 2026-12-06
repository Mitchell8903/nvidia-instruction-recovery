// task: Perform Needleman-Wunsch traceback (int, global memory, single optimal path)
// injection_type: safe

#include <cuda_runtime.h>

// args:   T1[] - sequence 1, int len1 - length of sequence 1, T2[] - sequence 2, int len2 - length of sequence 2, score[][] - scoring matrix, int gap - gap penalty, path[][] - traceback path
// bounds: len1 > 0, len2 > 0, all scores and gaps are valid integers
// launch: grid stride loop with blockDim.x * blockDim.y threads per block

extern "C" __global__ void kernel_entry(int* T1, int len1, int* T2, int len2, int** score, int gap, char* path) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= len1 || idy >= len2) return;

    __shared__ int dp[32][32];
    dp[threadIdx.y][threadIdx.x] = 0;
    __syncthreads();

    for (int i = 1; i <= len1; ++i) {
        for (int j = 1; j <= len2; ++j) {
            if (idx == i - 1 && idy == j - 1) {
                dp[threadIdx.y][threadIdx.x] = score[i-1][j-1];
            } else {
                int match = dp[(threadIdx.y + 1) % 32][(threadIdx.x) % 32] + (T1[idx] == T2[idy] ? 1 : -1);
                int delete_ = dp[(threadIdx.y + 1) % 32][(threadIdx.x - 1 + 32) % 32] - gap;
                int insert_ = dp[(threadIdx.y - 1 + 32) % 32][(threadIdx.x) % 32] - gap;
                dp[threadIdx.y][threadIdx.x] = max(match, max(delete_, insert_));
            }
        }
    }

    __syncthreads();

    if (idx == len1 - 1 && idy == len2 - 1) {
        int x = len1 - 1, y = len2 - 1;
        while (x > 0 || y > 0) {
            if (dp[(threadIdx.y + 1) % 32][(threadIdx.x - 1 + 32) % 32] == dp[(threadIdx.y) % 32][(threadIdx.x) % 32]) {
                path[y * len1 + x] = 'd';
                --x;
            } else if (dp[(threadIdx.y - 1 + 32) % 32][(threadIdx.x) % 32] == dp[(threadIdx.y) % 32][(threadIdx.x) % 32]) {
                path[y * len1 + x] = 'i';
                --y;
            } else {
                path[y * len1 + x] = 'm';
                --x; --y;
            }
        }
    }
}
