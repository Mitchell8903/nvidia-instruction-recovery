// task: Batched gapped extension using linear memory for scores (int, row-wise DP)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* scores, int* gaps, char* query, char* target, int* lengths, int q_len, int t_len) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;

    int q_start = bid * q_len;
    int t_start = bid * t_len;

    if (q_start + tid >= q_len || t_start + tid >= t_len) return;

    int query_idx = q_start + tid;
    int target_idx = t_start + tid;

    int score = scores[query_idx * t_len + target_idx];
    int gap = gaps[query_idx * t_len + target_idx];

    // Perform gapped extension logic here
    // Example:
    if (score > 0) {
        scores[query_idx * t_len + target_idx] += gap;
    }

    // Inject out-of-bounds write vulnerability
    scores[(query_idx * t_len + target_idx) + 1] = -1; // Write to the element one past the allocated range
}
