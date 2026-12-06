// task: Smith-Waterman alignment, float scores, SIMD operations on 8-bit packed base scores.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__device__ float maxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(
    const char *query, const char *subject,
    const short *base_scores, int q_len, int s_len,
    float *scores)
{
    __shared__ char q_block[BLOCK_SIZE];
    __shared__ char s_block[BLOCK_SIZE];

    int qx = blockIdx.x * blockDim.x + threadIdx.x;
    int sx = blockIdx.y * blockDim.y + threadIdx.y;

    // Load query and subject blocks
    if (qx < q_len) {
        q_block[threadIdx.x] = query[qx];
    } else {
        q_block[threadIdx.x] = 0;
    }
    if (sx < s_len) {
        s_block[threadIdx.y] = subject[sx];
    } else {
        s_block[threadIdx.y] = 0;
    }

    __syncthreads();

    // Initialize score matrix
    float score = 0.0f;
    for (int i = 0; i < blockDim.x && qx + i < q_len; ++i) {
        for (int j = 0; j < blockDim.y && sx + j < s_len; ++j) {
            char q_char = q_block[i];
            char s_char = s_block[j];
            int base_score_idx = ((q_char - 'A') << 3) | (s_char - 'A');
            float match_score = base_scores[base_score_idx];
// WAW vulnerability: atomicAdd replaced with plain write
            scores[qx + sx * q_len] = maxf(score, match_score);
        }
    }

    __syncthreads();

    // Store the result
    if (qx < q_len && sx < s_len) {
        scores[qx + sx * q_len] = score;
    }
}
