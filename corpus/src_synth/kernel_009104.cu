// task: Batched local alignment search within a specified genomic region (int, coordinate bounds, multiple queries)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   query_seq - input sequence of queries (char*)
//         ref_seq - reference genome sequence (char*)
//         query_len - length of each query sequence (int)
//         ref_len - length of reference genome sequence (int)
//         start_coord - starting coordinate of the genomic region (int)
//         end_coord - ending coordinate of the genomic region (int)
//         results - output array to store alignment scores (float*)
// bounds: 0 <= start_coord < end_coord <= ref_len
// launch: query_len * (end_coord - start_coord) blocks, query_len threads per block

__device__ float score_match(char a, char b) {
    return a == b ? 1.0f : 0.0f;
}

__device__ float local_alignment_score(const char* query_seq, const char* ref_seq, int query_len, int ref_len) {
    float max_score = -1.0f;
    for (int i = 0; i < query_len; ++i) {
        for (int j = 0; j < ref_len; ++j) {
            float score = score_match(query_seq[i], ref_seq[j]);
            if (score > max_score) {
                max_score = score;
            }
        }
    }
    return max_score;
}

extern "C" __global__ void kernel_entry(const char* query_seq, const char* ref_seq, int query_len, int ref_len, int start_coord, int end_coord, float* results) {
    int query_idx = blockIdx.x / query_len;
    int base_idx = blockIdx.x % query_len;
    int coord = base_idx + start_coord;

    if (coord >= end_coord) {
        return;
    }

    const char* ref_start = ref_seq + coord;
    float score = local_alignment_score(query_seq, ref_start, query_len, ref_len - coord);
    results[query_idx * query_len + base_idx] = score;  // OOB WRITE here
}
