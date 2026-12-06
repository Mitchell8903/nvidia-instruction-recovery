// task: Perform Smith-Waterman traceback (int, global memory, single optimal path)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   query: sequence to search in, pattern: sequence to find
// bounds: 0 <= i < M, 0 <= j < N
// launch: grid-stride loop with M threads per block and at least N blocks

extern "C" __global__ void kernel_entry(int* query, int* pattern, int* score_matrix, int M, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    const int i = idx / N;
    const int j = idx % N;

    __shared__ int dp[16][16];

    // Initialize shared memory
    dp[threadIdx.y][threadIdx.x] = 0;
    __syncthreads();

    if (i == 0 || j == 0) {
        dp[threadIdx.y][threadIdx.x] = 0;
    } else {
        const int match = (query[i - 1] == pattern[j - 1]) ? 2 : -1;
        dp[threadIdx.y][threadIdx.x] = max(0, max(dp[threadIdx.y - 1][threadIdx.x - 1] + match,
                                                  max(dp[threadIdx.y - 1][threadIdx.x], dp[threadIdx.y][threadIdx.x - 1])));
    }
    __syncthreads();

    // Write result back to global memory
    if (idx < M * N) {
        score_matrix[idx] = dp[threadIdx.y][threadIdx.x]; // Removed the guard, causing WAW race
    }
}
