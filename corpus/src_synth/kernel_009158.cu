// task: Semi-global alignment, float scores, shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_query, float* d_database, float* d_scores, int query_len, int db_len, int window_size) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < query_len && bid * window_size + tid <= db_len) { // Introduce out-of-bounds read here
        s_data[tid] = d_database[bid * window_size + tid];
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Compute scores using shared memory data
    int q_idx = bid * window_size + tid;
    if (q_idx < query_len) {
        for (int i = 0; i < db_len; ++i) {
            float score = d_query[q_idx] * s_data[i % query_len];
            atomicAdd(&d_scores[bid], score);
        }
    }
}
