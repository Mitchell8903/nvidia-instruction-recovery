// task: Multi-head attention layer (float, concatenated outputs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *output, const float *query, const float *key, const float *value, int batch_size, int num_heads, int head_dim
// bounds: batch_size > 0, num_heads > 0, head_dim > 0, query, key, value, and output have the appropriate dimensions
// launch: (batch_size * num_heads) x head_dim

__device__ float dot_product(float* q, float* k, int dim) {
    float result = 0.0f;
    for (int i = 0; i < dim; ++i) {
        result += q[i] * k[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *output, const float *query, const float *key, const float *value, int batch_size, int num_heads, int head_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_heads * head_dim) return;

    int batch_id = idx / (num_heads * head_dim);
    int head_id = (idx % (num_heads * head_dim)) / head_dim;
    int dim_id = idx % head_dim;

    float q_value = query[(batch_id * num_heads + head_id) * head_dim + dim_id];
    float max_dot_product = -1e9f;
    float attention_score = 0.0f;

    // Compute dot products for all keys
    for (int j = 0; j < batch_size * num_heads * head_dim; ++j) {
        int other_batch_id = j / (num_heads * head_dim);
        int other_head_id = (j % (num_heads * head_dim)) / head_dim;
        if (other_batch_id == batch_id && other_head_id == head_id) {
            float k_value = key[j];
            float dot = q_value * k_value;
            max_dot_product = fmaxf(max_dot_product, dot);
            attention_score += exp(dot - max_dot_product); // WAW race here
        }
    }

    __syncthreads();

    // Normalize attention scores
    attention_score = exp(attention_score - max_dot_product) / attention_score;

    // Compute weighted sum of values
    float output_value = 0.0f;
    for (int j = 0; j < batch_size * num_heads * head_dim; ++j) {
        int other_batch_id = j / (num_heads * head_dim);
        int other_head_id = (j % (num_heads * head_dim)) / head_dim;
        if (other_batch_id == batch_id && other_head_id == head_id) {
            float v_value = value[j];
            output_value += attention_score * v_value;
        }
    }

    // Store result
    output[idx] = output_value;
}
