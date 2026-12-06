// task: Needleman-Wunsch score matrix calculation with `__ldg` for cached global reads (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1_len: length of sequence 1, seq2_len: length of sequence 2, 
//         scores: pointer to score matrix, gap_penalty: penalty for gaps,
//         d_ptr: pointer to device-side data structure (if needed)
// bounds: seq1_len and seq2_len are non-negative integers
// launch: grid size should be (seq1_len + block_size - 1) / block_size, 
//         block size should be a power of two for efficient memory access

extern "C" __global__ void kernel_entry(int seq1_len, int seq2_len, float* scores, float gap_penalty, const char* d_seq1, const char* d_seq2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < seq1_len * seq2_len) {
        int i = idx / seq2_len;
        int j = idx % seq2_len;

        float match_score = (d_seq1[i] == d_seq2[j]) ? 1.0f : -1.0f;
        float max_value = -1.0e38f;

        if (i > 0 && j > 0) {
            max_value = __ldg(&scores[(i - 1) * seq2_len + j - 1]);
        }
        if (i > 0) {
            max_value = fmax(max_value, __ldg(&scores[(i - 1) * seq2_len + j]) - gap_penalty);
        }
        if (j > 0) {
            max_value = fmax(max_value, __ldg(&scores[i * seq2_len + j - 1]) - gap_penalty);
        }

        scores[idx] = match_score + max_value;
    }
}
