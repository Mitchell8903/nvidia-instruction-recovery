// task: Batch processing: 3x3 Erosion on N binary masks using grid-stride loop
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   masks (input), out_masks (output), n (number of masks)
// bounds: each mask is a 2D array of size MxN, where M=3 and N=3
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(char* __restrict__ masks, char* __restrict__ out_masks, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int M = 3, N = 3;
    const int mask_idx = idx * M * N;
    const int out_mask_idx = idx * M * N;

    // Initialize shared memory for the current block
    __shared__ char shared_masks[M][N];

    // Load data into shared memory with bounds checking
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            if (idx * M + i >= n || idx * N + j >= n) continue;
            shared_masks[i][j] = masks[mask_idx + i * N + j];
        }
    }

    // Perform erosion with grid-stride loop
    for (int mask_idx = blockIdx.x * blockDim.x; mask_idx < n; mask_idx += blockDim.x) {
        const int out_mask_idx = mask_idx * M * N;
        bool eroded = false;

        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                if (!shared_masks[i][j]) {
                    eroded = true;
                    break;
                }
            }
            if (eroded) break;
        }

        out_masks[out_mask_idx] = eroded ? 0 : 1;
    }
}
