// task: Generate Smith-Waterman alignment scores for a query against a database (int, batched, top-K)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   query_seq [query sequence], db_seq [database sequences], out_scores [output scores]
// bounds: 0 <= query_idx < num_queries, 0 <= db_idx < num_dbs, 0 <= i < seq_len, 0 <= j < seq_len
// launch: (num_queries, num_dbs, 1)
extern "C" __global__ void kernel_entry(int* query_seq, int* db_seq, float* out_scores) {
    const int num_queries = gridDim.x;
    const int num_dbs = gridDim.y;

    const int query_idx = blockIdx.x;
    const int db_idx = blockIdx.y;

    const int seq_len = blockDim.x;

    if (query_idx >= num_queries || db_idx >= num_dbs) return;

    int* q_seq = &query_seq[query_idx * seq_len];
    int* d_seq = &db_seq[db_idx * seq_len];

    float score = 0.0f;
    for (int i = 0; i < seq_len; ++i) {
        for (int j = 0; j < seq_len; ++j) {
            if (q_seq[i] == d_seq[j]) {
                score += 1.0f;
            } else {
                score -= 1.0f;
            }
        }
    }

    // Removed __syncthreads() here
    out_scores[query_idx * num_dbs + db_idx] = score;  // Potential WAR race here
}
