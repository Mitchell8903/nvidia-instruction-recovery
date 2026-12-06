// task: Parallel processing of query sequence for BLAST-like neighborhood word generation (int, thresholded)
// injection_type: safe

#include <cuda_runtime.h>

// args:   char* queries: input query sequences
//         int* query_lengths: lengths of input query sequences
//         int* neighborhood_words: output neighborhood words
//         int threshold: minimum value for inclusion in neighborhood words
// bounds: queries and query_lengths are valid pointers to arrays of length num_queries
// launch: grid size (num_queries, 1), block size (1, 1)
extern "C" __global__ void kernel_entry(char* queries, int* query_lengths, int* neighborhood_words, int threshold) {
    const int query_idx = blockIdx.x;
    if (query_idx >= gridDim.x) return;

    const int query_len = query_lengths[query_idx];
    for (int i = 0; i < query_len - 2; ++i) {
        const char* word_start = queries + query_idx * query_len + i;
        int word_value = 0;
        for (int j = 0; j < 3; ++j) {
            word_value += static_cast<int>(word_start[j]) << (8 * (2 - j));
        }
        if (word_value >= threshold) {
            neighborhood_words[query_idx * (query_len - 2) + i] = word_value;
        } else {
            neighborhood_words[query_idx * (query_len - 2) + i] = -1; // Indicates invalid
        }
    }
}
