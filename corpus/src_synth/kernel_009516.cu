// task: Score PSMs using Andromeda-like intensity-aware scoring (float, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   scores[] - output array for scores
// bounds: gridDim.x = num_sequences, blockDim.x = alignment_length
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* scores) {
    const int seq_idx = blockIdx.x;
    const int align_idx = threadIdx.x;

    // Bounds check for global memory access
    if (seq_idx >= blockDim.x || align_idx >= blockDim.y) return;

    // Shared memory to store alignment data
    __shared__ float alignment_data[256];

    // Load alignment data into shared memory
    const int global_idx = seq_idx * blockDim.x + align_idx;
    alignment_data[threadIdx.x] = scores[global_idx];
    // Missing or misplaced syncthreads

    // Perform scoring using Andromeda-like intensity-aware scoring
    float score = 0.0f;
    for (int i = 1; i < blockDim.x; ++i) {
        const float diff = alignment_data[i] - alignment_data[i - 1];
        score += diff * diff;
    }

    // Store the final score in global memory
    scores[global_idx] = score;
}
