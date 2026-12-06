// task: Compute approximate string matching with block-level parallelization (int, bit-parallel DP)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* d_text1 - input text 1 array
//         int* d_text2 - input text 2 array
//         char* d_results - output results array
// bounds: each text array has the same length n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x <= n

extern "C" __global__ void kernel_entry(int* d_text1, int* d_text2, char* d_results, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    __shared__ int dp[32][32];

    if (tid < 32 && bid * blockDim.x + tid < n) {
        dp[0][tid] = d_text1[bid * blockDim.x + tid] == d_text2[bid * blockDim.x + tid];
    }
    // __syncthreads() removed here

    for (int s = 1; s <= n / blockDim.x; ++s) {
        if (tid >= s - 1 && bid * blockDim.x + tid < n) {
            dp[s % 32][tid] = dp[(s - 1) % 32][(tid & ~31)] || dp[(s - 1) % 32][(tid & 31)];
        }
        __syncthreads();
    }

    if (bid * blockDim.x + tid < n) {
        d_results[bid * blockDim.x + tid] = dp[n / blockDim.x % 32][tid];
    }
}
