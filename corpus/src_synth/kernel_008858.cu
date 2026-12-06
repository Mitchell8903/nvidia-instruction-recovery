// task: Smith-Waterman banded alignment score computation (int, fixed band, protein)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a_ptr: pointer to query sequence, b_ptr: pointer to database sequence, out_ptr: pointer to output scores
// bounds: a_len <= 1024, b_len <= 1024, band_width >= 1, band_width <= min(a_len, b_len)
// launch: grid size (a_len + band_width - 1) / block_size, block size (min(b_len, band_width) + 31) / 32
extern "C" __global__ void kernel_entry(int* a_ptr, int* b_ptr, int* out_ptr, int a_len, int b_len, int band_width) {
    const int a_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (a_idx >= a_len || b_idx >= b_len) return;

    __shared__ int dp[32][32];

    int i = a_idx - band_width;
    int j = b_idx - band_width;

    int max_score = 0;
    for (int k = 0; k < 2 * band_width + 1; ++k) {
        if (i + k >= a_len || j + k >= b_len) continue;

        int score = (a_ptr[i + k] == b_ptr[j + k]) ? 1 : -1;
        dp[threadIdx.y][threadIdx.x] = max(0, dp[threadIdx.y][threadIdx.x - 1] + score);
        dp[threadIdx.y][threadIdx.x] = max(dp[threadIdx.y][threadIdx.x], dp[threadIdx.y - 1][threadIdx.x] + score);
        dp[threadIdx.y][threadIdx.x] = max(dp[threadIdx.y][threadIdx.x], dp[threadIdx.y - 1][threadIdx.x - 1] + score);

        max_score = max(max_score, dp[threadIdx.y][threadIdx.x]);
    }

    if (threadIdx.x < blockDim.x) {
        __syncthreads();
    }

    if (a_idx < a_len && b_idx < b_len) {
        out_ptr[a_idx * b_len + b_idx] = max_score;
    }
}
