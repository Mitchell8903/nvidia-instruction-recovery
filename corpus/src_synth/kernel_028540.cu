// task: Compute attention output using scores and Value matrix for half-precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* scores, const float* values, int batch_size, int query_len, int key_len, int value_dim) {
    const int batch = blockIdx.x;
    const int q = blockIdx.y;
    const int k = threadIdx.x;

    if (k >= key_len || batch >= batch_size || q >= query_len) return;

    float sum = 0.0f;
    for (int i = 0; i < value_dim; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        sum += scores[batch * query_len * key_len + q * key_len + k] * values[batch * key_len * value_dim + k * value_dim + i];
    }

    output[batch * query_len * value_dim + q * value_dim + k] = sum;
}
