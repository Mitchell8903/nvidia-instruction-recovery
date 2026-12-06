// task: Hash table (int key, int val) supporting range queries over keys (chaining, sorted buckets)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define BUCKET_SIZE 16

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* queries, int* results, int num_keys, int num_queries) {
    __shared__ int shared_keys[BUCKET_SIZE];
    __shared__ int shared_vals[BUCKET_SIZE];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    shared_keys[tid] = INT_MAX;
    shared_vals[tid] = 0;

    int query = queries[bid];
    int start = query * BUCKET_SIZE;
    int end = min(start + BUCKET_SIZE, num_keys);

    for (int i = start; i < end; ++i) {
        if (keys[i] == query) {
            shared_keys[tid] = keys[i];
            shared_vals[tid] = vals[i]; // Removed __syncthreads()
            break;
        }
    }

    // Write results to global memory
    int write_pos = bid * BUCKET_SIZE + tid;
    if (write_pos < num_queries) {
        results[write_pos] = shared_vals[tid];
    }
}
