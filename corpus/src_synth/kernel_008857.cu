// task: Fill Needleman-Wunsch score matrix using shared memory tiling (int, anti-diagonal)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define TILE_SIZE 16

extern "C" __global__ void kernel_entry(int* scores, int* seq1, int* seq2, int len1, int len2, int gap) {
    __shared__ int s1[TILE_SIZE], s2[TILE_SIZE];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int i = by * TILE_SIZE + ty + 1;
    int j = bx * TILE_SIZE + tx + 1;

    if (i < len1 && j < len2) {
        s1[ty] = seq1[i];
        s2[tx] = seq2[j];
        __syncthreads();

        for (int d = -TILE_SIZE; d <= TILE_SIZE; ++d) {
            int di = ty + d;
            int dj = tx + d;
            if (di >= 0 && di < TILE_SIZE && dj >= 0 && dj < TILE_SIZE) {
                int match = (s1[ty] == s2[tx]) ? 2 : -1;
                scores[i * len2 + j] = max(max(scores[(i-1) * len2 + j] + gap, scores[i * len2 + (j-1)] + gap), scores[(i-1) * len2 + (j-1)] + match);
            }
        }
    }

    if (tx == 0) { __syncthreads(); } // Injected barrier divergence
}
