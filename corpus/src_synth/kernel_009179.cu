// task: Smith-Waterman alignment, int scores, query vs multiple targets, one target per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* query,
    int* targets,
    int* scores,
    int q_len,
    int t_len) {
    
    const int q_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_idx >= q_len) return;

    const int target_value = targets[q_idx];
    int max_score = -2147483648; // Initialize to smallest possible value for 32-bit integer

    for (int t_idx = 0; t_idx < t_len; ++t_idx) {
        if (target_value == targets[t_idx]) {
            const int score = scores[q_idx * t_len + t_idx];
            if (score > max_score) {
                max_score = score;
            }
        }
    }

    // Write the result back to global memory
    scores[q_idx] = max_score; // Vulnerability: out-of-bounds write here
}
