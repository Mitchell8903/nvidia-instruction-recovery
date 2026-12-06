// task: Needleman-Wunsch alignment, float scores, shared memory tiled, single pair.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq1: pointer to the first sequence (char*), len1: length of the first sequence (int),
//         seq2: pointer to the second sequence (char*), len2: length of the second sequence (int),
//         scores: pointer to score matrix (float*)
// bounds: len1, len2 <= 1024
// launch: gridDim.x * blockDim.x >= len1 + 1, gridDim.y * blockDim.y >= len2 + 1

__device__ float max3(float a, float b, float c) {
    return fmaxf(fmaxf(a, b), c);
}

extern "C" __global__ void kernel_entry(char* seq1, int len1, char* seq2, int len2, float* scores) {
    extern __shared__ float s[];
    
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row == 0 || col == 0) return;

    // Bounds check
    if (row > len2 || col > len1) return;

    const int idx = row * len1 + col;
    float* s_ptr = &s[256];

    // Initialize shared memory
    s[threadIdx.x] = (col == 1 ? 0.0f : s[col - 2]);
    s[256 + threadIdx.y] = (row == 1 ? 0.0f : s[256 + col - 2]);

    if (threadIdx.x > 0 && threadIdx.y > 0) {
        float match = seq1[col - 1] == seq2[row - 1] ? scores[(int)seq1[col - 1]] : -1.0f;
        s_ptr[threadIdx.x] = max3(s_ptr[threadIdx.x - 1], s_ptr[threadIdx.x], s[256 + threadIdx.y - 1]) + match;
    }

    // Move syncthreads here to introduce raw data race
    __syncthreads();

    if (row == len2 && col == len1) {
        scores[idx] = s_ptr[blockDim.x - 1];
    }
}
