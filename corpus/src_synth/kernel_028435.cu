// task: Batched float cosine similarity for multiple query-key pairs
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   q_ptr (float pointer to queries), k_ptr (float pointer to keys), n_queries (int number of queries), n_keys (int number of keys), out_ptr (float pointer to output similarities)
// bounds: 0 <= q_ptr[i] < n_queries, 0 <= k_ptr[i] < n_keys
// launch: gridDim.x * blockDim.x >= n_queries * n_keys

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ float norm(float* vec, int size) {
    float sum = dotProduct(vec, vec, size);
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* q_ptr, float* k_ptr, int n_queries, int n_keys, float* out_ptr) {
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= n_queries * n_keys) return;

    int key_idx = query_idx % n_keys;
    int query_start = query_idx / n_keys * n_keys;
    float q_norm = norm(q_ptr + query_start, n_keys);
    float k_norm = norm(k_ptr + key_idx * n_keys, n_keys);

    if (q_norm == 0.0f || k_norm == 0.0f) {
        out_ptr[query_idx] = 0.0f;
    } else {
        if (threadIdx.x < n_keys) { __syncthreads(); }
        out_ptr[query_idx] = dotProduct(q_ptr + query_start, k_ptr + key_idx * n_keys, n_keys) / (q_norm * k_norm);
    }
}
