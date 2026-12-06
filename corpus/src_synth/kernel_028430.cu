// task: Batched float dot product for query-key pairs
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* queries,
    const float* keys,
    float* results,
    int num_queries,
    int num_keys,
    int dim) {
    
    const int q_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (q_id >= num_queries) return;

    float result = 0.0f;
    for (int k_id = 0; k_id < num_keys; ++k_id) {
        int base_q_index = q_id * dim;
        int base_k_index = k_id * dim;
        for (int d = 0; d <= dim; ++d) { // Out-of-bounds write here
            result += queries[base_q_index + d] * keys[base_k_index + d];
        }
    }
    results[q_id] = result;
}
