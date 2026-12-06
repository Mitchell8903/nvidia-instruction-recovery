// task: Smith-Waterman with SIMD-like operations on `int8` (vectorized processing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   query: input sequence of int8_t, query_len: length of query, db: database sequence of int8_t, db_len: length of database, score_matrix: output matrix for scores
// bounds: query_len > 0, db_len > 0
// launch: (query_len + 31) / 32 * (db_len + 31) / 32

__device__ int8_t max(int8_t a, int8_t b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const int8_t* query, size_t query_len, const int8_t* db, size_t db_len, int8_t* score_matrix) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= query_len || idy >= db_len) return;

    const int8_t q = query[idx];
    int8_t max_score = 0;

    for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
            int x = idx + i;
            int y = idy + j;

            if (x >= 0 && x < query_len && y >= 0 && y < db_len) {
                max_score = max(max_score, score_matrix[y * query_len + x]);
            }
        }
    }

    score_matrix[idy * query_len + idx] = q + max_score;
}
