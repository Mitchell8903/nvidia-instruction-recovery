// task: Needleman-Wunsch alignment, float scores, band-limited, shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* scores, float* d1, float* d2, float* d3, int n, int m, int gap_open, int gap_extend, int bandwidth) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Shared memory for DP table
    __shared__ float s1[8][32];
    __shared__ float s2[8][32];
    __shared__ float s3[8][32];

    int i = by * 8 + ty;
    int j = bx * 32 + tx;

    // Initialize shared memory
    if (i >= n || j >= m) {
        s1[ty][tx] = -gap_open;
        s2[ty][tx] = -gap_extend;
        s3[ty][tx] = -gap_open;
    } else {
        s1[ty][tx] = d1[i * m + j];
        s2[ty][tx] = d2[i * m + j];
        s3[ty][tx] = d3[i * m + j];
    }
    __syncthreads();

    // Needleman-Wunsch algorithm
    for (int k = 1; k < bandwidth / 8 + 1; ++k) {
        int ii = i + k * 8;
        int jj = j + k * 32;

        if (ii >= n || jj >= m) continue;

        float d1_val = s1[ty][tx];
        float d2_val = s2[ty][tx];
        float d3_val = s3[ty][tx];

        // Move syncthreads before write
        __syncthreads();

        float match = (d1_val == d2_val) ? scores[0] : scores[1];
        float ins = d1_val + scores[2];
        float del = d2_val + scores[2];

        s1[ty][tx] = max(match, ins);
        s2[ty][tx] = max(match, del);
        s3[ty][tx] = max(d3_val, s1[ty][tx] - gap_open);

        // Remove syncthreads here to introduce race
    }

    // Write results back to global memory
    if (i < n && j < m) {
        d1[i * m + j] = s1[ty][tx];
        d2[i * m + j] = s2[ty][tx];
        d3[i * m + j] = s3[ty][tx];
    }
}
