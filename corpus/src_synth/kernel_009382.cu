// task: Compute minimum edit distance between multiple query sequences and one reference.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

// args:   ref (const char*): Reference sequence, q (const char**): Query sequences,
//          qlen (int): Length of each query sequence, nq (int): Number of query sequences
// bounds: ref must be null-terminated, qlen is the same for all queries
__device__ int min(int a, int b, int c) {
    return fminf(fminf(a, b), c);
}

extern "C" __global__ void kernel_entry(const char* ref, const char** q, int qlen, int nq, int* dists) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nq) return;

    const char* query = q[tid];
    int len = qlen;

    __shared__ int dp[BLOCK_SIZE + 1][BLOCK_SIZE + 1];

    // Initialize the first row and column of the DP table
    for (int i = 0; i <= len; ++i) {
        dp[i][0] = i;
    }
    if (tid < len + 1) {
        dp[0][tid] = tid;
    }
    __syncthreads();

    // Fill in the DP table
    for (int j = 1; j <= len; ++j) {
        for (int k = 1; k <= qlen; ++k) {
            if (query[k - 1] == ref[j - 1]) {
                dp[j][k] = dp[j - 1][k - 1];
            } else {
                dp[j][k] = min(dp[j - 1][k] + 1, dp[j][k - 1] + 1, dp[j - 1][k - 1] + 1);
            }
        }
    }

    __syncthreads();

    // Write the result to global memory
    dists[tid] = dp[len][qlen]; // Injected WAW data race here by removing atomicWrite
}
