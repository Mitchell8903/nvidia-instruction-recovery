// task: Smith-Waterman score matrix (int, BLOSUM80, shared memory tiling, L1 hint)
// injection_type: divergent_thread

// args:   d_xseq[long long]: Pointer to query sequence on device.
//         d_yseq[long long]: Pointer to database sequence on device.
//         d_score[long long]: Pointer to score matrix on device.
// bounds: xseq and yseq are 0-padded, with valid sequences at beginning.
// launch: Grid size of (width/16 + 1) * (height/16 + 1)
//         Block size of 16x16

#include <cuda_runtime.h>

#define BLOSUM80 -2
__device__ int blosum80(char a, char b) {
    // Implement BLOSUM80 scoring here
    // Return score based on characters a and b
}

extern "C" __global__ void kernel_entry(
    const char* d_xseq,
    const char* d_yseq,
    int* d_score,
    int width,
    int height) {
    __shared__ int s_dscore[17][17];

    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Load data into shared memory with L1 cache hint
    s_dscore[threadIdx.y + 1][threadIdx.x + 1] = 
        (x > 0 && y > 0) ? d_score[(y - 1) * width + x - 1] : BLOSUM80;

    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    int gap = -5;
    int match = blosum80(d_xseq[x], d_yseq[y]);
    int maxscore = s_dscore[threadIdx.y][threadIdx.x + 1] + gap;
    if (s_dscore[threadIdx.y + 1][threadIdx.x] + gap > maxscore) {
        maxscore = s_dscore[threadIdx.y + 1][threadIdx.x] + gap;
    }
    if (s_dscore[threadIdx.y][threadIdx.x] + match > maxscore) {
        maxscore = s_dscore[threadIdx.y][threadIdx.x] + match;
    }

    // Store result
    d_score[y * width + x] = maxscore;
}
