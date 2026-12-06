// task: Compute Smith-Waterman scores with `int8` using warp-level SIMD operations (packed DNA)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* d_query, int8_t* d_database, int32_t* d_scores, int32_t query_len, int32_t database_len) {
    const int tid = threadIdx.x;
    const int wid = blockIdx.x * blockDim.x + threadIdx.x;

    if (wid >= query_len * database_len) return;

    const int query_idx = wid / database_len;
    const int db_idx = wid % database_len;

    int32_t score = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t q_base = d_query[query_idx * 4 + i];
        int8_t db_base = d_database[db_idx * 4 + i];
        // Example scoring: match=1, mismatch=-1, gap=-2
        score += (q_base == db_base) ? 1 : -1;
    }

    if (tid % 2 == 0) {
        __syncthreads();
    }
    d_scores[wid] = score;
}
