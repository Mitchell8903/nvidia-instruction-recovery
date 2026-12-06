// task: Generate Needleman-Wunsch alignment scores for a query against a database (float, batched, top-K)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_query, float* d_database, float* d_scores, int query_len, int db_len, int batch_size) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= batch_size || col >= db_len) return;

    float max_score = -1.0f;
    for (int i = 0; i < query_len; ++i) {
        float score = d_query[row * query_len + i] * d_database[col];
        if (score > max_score) {
            max_score = score;
        }
    }

    __syncthreads(); // Missing barrier here

    d_scores[row * db_len + col] = max_score; // Write after read race
}
