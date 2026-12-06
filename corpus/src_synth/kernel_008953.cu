// task: Banded Needleman-Wunsch traceback (int, dynamic band, coordinate list output)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_query - query sequence data
//         d_db    - database sequence data
//         d_score - scoring matrix
//         d_band  - dynamic band widths
//         d_trace - trace matrix for output
// bounds: N, M <= 1024 (sequence lengths), B max 512 (band width)
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x
//         gridDim.y = (M + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(int* d_query, int* d_db, int* d_score, int* d_band, int* d_trace) {
    const int N = gridDim.x * blockDim.x;
    const int M = gridDim.y * blockDim.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= N || j >= M) return;

    const int b = d_band[i * M / 2 + j];
    const int s0 = i - b < 0 ? 0 : i - b;
    const int s1 = i + b >= N ? N : i + b;

    if (j < s0 || j > s1) {
        d_trace[i * M + j] = 0; // Outside band, no traceback
        return;
    }

    int max_score = -2147483647; // Initialize with minimum int value
    int argmax;

    if (i == 0 && j == 0) {
        d_trace[i * M + j] = 0; // Start of matrix, no traceback
        return;
    }

    for (int k = -1; k <= 1; ++k) {
        const int ii = i + k;
        const int jj = j - k;
        if (ii >= s0 && ii < s1) {
            int score = d_score[ii * M + jj]; // Out-of-bounds read here
            if (score > max_score) {
                max_score = score;
                argmax = k == 0 ? 1 : (k == 1 ? 2 : 3);
            }
        }
    }

    d_trace[i * M + j] = argmax;
}
