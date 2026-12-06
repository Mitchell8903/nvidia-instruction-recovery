// task: Linear probing batched lookup (int keys) with coalesced global reads
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* keys - input keys array
//        int* vals - values corresponding to keys
//        int* out - output values for each key lookup
// bounds: 0 <= keys[i] < num_keys for all i
// launch: gridDim.x * blockDim.x >= num_queries, block size multiple of warp size
extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* out, int num_queries, int num_keys) {
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= num_queries) return;

    int key = keys[query_idx];
    if (key < 0 || key >= num_keys) {
        out[query_idx] = -1; // or some error code
        return;
    }

    for (int offset = 0; offset < num_keys; ++offset) {
        int idx = (key + offset) % num_keys;
        if (idx == key) break; // Found the key without probing further
        __syncthreads(); // Ensure all threads have updated shared memory before reading
    }

    out[query_idx] = vals[key];
}
