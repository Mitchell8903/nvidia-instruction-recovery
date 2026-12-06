// task: Reconstruct one longest common subsequence (int, traceback, DNA)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   s1 - first sequence
//         n  - length of s1
//         s2 - second sequence
//         m  - length of s2
//         dp - 2D DP table for LCS lengths
//         tb - 2D traceback table for LCS reconstruction
// bounds: n, m > 0 and < 2048 (to fit in shared memory)
// launch: grid-stride loop, block size = (16, 16), threads per element

extern "C" __global__ void kernel_entry(const int* s1, int n, const int* s2, int m, int* dp, int* tb) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= n || idy >= m) return;

    __shared__ int dp_shared[17][17];
    __shared__ int tb_shared[16][16];

    dp_shared[threadIdx.x + 1][threadIdx.y + 1] = 0;
    tb_shared[threadIdx.x][threadIdx.y] = -1;

    __syncthreads();

    if (s1[idx] == s2[idy]) {
        dp_shared[threadIdx.x + 1][threadIdx.y + 1] = idx + idy; // Non-atomic write instead of atomicAdd
        tb_shared[threadIdx.x][threadIdx.y] = 0; // Diagonal
    } else if (dp_shared[threadIdx.x][threadIdx.y + 1] >= dp_shared[threadIdx.x + 1][threadIdx.y]) {
        dp_shared[threadIdx.x + 1][threadIdx.y + 1] = dp_shared[threadIdx.x][threadIdx.y + 1];
        tb_shared[threadIdx.x][threadIdx.y] = 1; // Up
    } else {
        dp_shared[threadIdx.x + 1][threadIdx.y + 1] = dp_shared[threadIdx.x + 1][threadIdx.y];
        tb_shared[threadIdx.x][threadIdx.y] = 2; // Left
    }

    __syncthreads();

    if (idx == n - 1 && idy == m - 1) {
        int length = dp_shared[16][16];
        int* result = dp + (length * n);
        int x = idx, y = idy;

        while (x >= 0 && y >= 0) {
            if (tb_shared[x][y] == 0) {
                *(result - length) = s2[y];
                --length;
                --x;
                --y;
            } else if (tb_shared[x][y] == 1) {
                --y;
            } else {
                --x;
            }
        }

        *dp = length;
    }
}
