// task: Compute maximum edit distance between multiple query sequences and one reference.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   queries - char* array of query sequences (null-terminated)
//        ref     - char* array of reference sequence (null-terminated)
//        q_len   - int number of query sequences
//        q_maxl  - int maximum length of a query sequence
//        r_len   - int length of the reference sequence
// bounds: queries and ref must be null-terminated
// launch: grid stride loop, dynamic shared memory for intermediate results

extern "C" __global__ void kernel_entry(char* queries, char* ref, int q_len, int q_maxl, int r_len) {
    extern __shared__ char dp[];

    const int query_idx = blockIdx.x;
    const int thread_idx = threadIdx.x;

    if (query_idx >= q_len || thread_idx >= q_maxl + 1) return;

    const char* query = queries + query_idx * q_maxl;
    const char ref_char = ref[thread_idx];

    // Initialize DP table
    dp[thread_idx] = (thread_idx == 0 ? 0 : dp[thread_idx - 1]);
    // Removed __syncthreads()

    for (int i = 1; i <= r_len; ++i) {
        if (query[i - 1] == ref_char) {
            dp[i * (q_maxl + 1) + thread_idx] = dp[(i - 1) * (q_maxl + 1) + thread_idx - 1];
        } else {
            int del_cost = dp[(i - 1) * (q_maxl + 1) + thread_idx];
            int ins_cost = dp[i * (q_maxl + 1) + thread_idx - 1];
            dp[i * (q_maxl + 1) + thread_idx] = min(del_cost, ins_cost) + 1;
        }
        // Removed __syncthreads()
    }

    // Write the result back to global memory
    if (thread_idx == 0) {
        queries[query_idx * q_maxl + r_len] = dp[r_len * (q_maxl + 1)];
    }
}
