// task: Smith-Waterman alignment, int scores, shared memory for score matrix, global for traceback.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* d_query, int* d_db, int* d_scores, int q_len, int db_len, int gap_open, int gap_ext, int max_score) {
    __shared__ int s_scores[16][16];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= q_len || j >= db_len) return;

    // Initialize shared memory
    s_scores[threadIdx.y][threadIdx.x] = (i == 0 || j == 0) ? -max_score : 0;
    __syncthreads();

    int match = d_query[i] == d_db[j];
    int score = max(
        s_scores[threadIdx.y - 1][threadIdx.x] + gap_open,
        s_scores[threadIdx.y][threadIdx.x - 1] + gap_open
    ) + gap_ext * (match ? 0 : 1);

    // Fill shared memory with maximum scores
    if (score > s_scores[threadIdx.y][threadIdx.x]) {
        s_scores[threadIdx.y][threadIdx.x] = score;
    }
    __syncthreads();

    // Write back to global memory
    d_scores[i * db_len + j] = max(s_scores[threadIdx.y][threadIdx.x], 0);
}
