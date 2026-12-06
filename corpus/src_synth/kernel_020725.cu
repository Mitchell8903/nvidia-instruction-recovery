// task: Attention mechanism Q*K^T computation for a single head
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Q (query matrix), K (key matrix), out (output matrix)
// bounds: Q, K, and out must have dimensions [batch_size, query_count, key_count]
// launch: block size should match the key_count dimension

extern "C" __global__ void kernel_entry(float* Q, float* K, float* out, int batch_size, int query_count, int key_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= query_count) return;

    for (int b = 0; b < batch_size; ++b) {
        float sum = 0.0f;
        for (int k = 0; k <= key_count; ++k) { // Out-of-bounds read here
            float q = Q[b * query_count * key_count + row * key_count + k];
            float k_t = K[b * key_count * key_count + k * query_count + row];
            sum += q * k_t;
        }
        out[b * query_count * key_count + row * key_count + row] = sum;
    }
}
