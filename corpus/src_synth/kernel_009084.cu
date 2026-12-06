// task: Smith-Waterman with backtrace pointers stored in `int` packed with direction flags (single path)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* d_query, char* d_database, int* d_scores, int* d_pointers, int query_len, int db_len, int gap_open, int gap_ext) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)query_len * db_len) return;

    int q_idx = tid / db_len;
    int db_idx = tid % db_len;
    char* query = d_query + q_idx * query_len;
    char* database = d_database + db_idx * query_len;

    if (q_idx == 0 || db_idx == 0) {
        d_pointers[tid] = 0; // boundary condition
        return;
    }

    int score_diag = d_scores[(q_idx - 1) * db_len + db_idx - 1];
    int score_up = d_scores[q_idx * db_len + db_idx - 1];
    int score_left = d_scores[(q_idx - 1) * db_len + db_idx];

    int max_score = score_diag;
    int max_dir = 0;

    if (score_up > max_score) {
        max_score = score_up;
        max_dir = 1; // up
    }

    if (score_left > max_score) {
        max_score = score_left;
        max_dir = 2; // left
    }

    d_scores[q_idx * db_len + db_idx] = max_score + (query[q_idx - 1] == database[db_idx - 1] ? gap_ext : gap_open); // WAW race here
    d_pointers[tid] = ((long long)max_score << 3) | max_dir;
}
