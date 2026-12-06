// task: Batched Layer Normalization for float embedding sequences
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, float* means, float* vars, float* output, int batch_size, int seq_len, float epsilon) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * seq_len) return;

    long long emb_idx = idx / seq_len * seq_len; // Base index for current sequence
    int seq_idx = idx % seq_len;               // Index within the sequence

    float sum = 0.0f, sum_squares = 0.0f;
    __shared__ float shared_sum[256];
    __shared__ float shared_sum_squares[256];

    for (int j = seq_idx; j < seq_len; j += blockDim.x) {
        sum += embeddings[emb_idx + j];
        sum_squares += embeddings[emb_idx + j] * embeddings[emb_idx + j];
    }
    __syncthreads();

    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) {
        shared_sum[tid] = sum;
        shared_sum_squares[tid] = sum_squares;
    } else {
        shared_sum[tid] = 0.0f;
        shared_sum_squares[tid] = 0.0f;
    }
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
            shared_sum_squares[tid] += shared_sum_squares[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        means[idx / seq_len] = shared_sum[0] / seq_len;
        vars[idx / seq_len] = fmaxf(shared_sum_squares[0] / seq_len - means[idx / seq_len] * means[idx / seq_len], epsilon);
    }

    __syncthreads();

    float normalized = (embeddings[idx] - means[idx / seq_len]) / sqrt(vars[idx / seq_len]);
    output[idx] = normalized;
}
