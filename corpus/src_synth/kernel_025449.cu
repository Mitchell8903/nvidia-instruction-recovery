// task: Perform Embedding lookup (gather operation) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   index: int*, embeddings: float**, out: float*
// bounds: index is within [0, num_embeddings], embeddings[i] points to a valid float[embedding_dim]
// launch: gridDim.x * blockDim.x >= num_embeddings

__device__ void gather_embedding(const int* __restrict__ index, const float** __restrict__ embeddings, float* __restrict__ out, int embedding_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < embedding_dim) {
        out[idx] = 0.0f;
        for (int i = 0; i < gridDim.y; ++i) {
            const float* emb = embeddings[i];
            int idx_i = idx + i * embedding_dim;
            int idx_j = index[idx_i];
            if (idx_j >= 0 && idx_j < embedding_dim) {
                out[idx] += emb[idx_j]; // OOB write: out[idx+1]
            }
        }
    }
}

extern "C" __global__ void kernel_entry(const int* __restrict__ index, const float** __restrict__ embeddings, float* __restrict__ out, int num_embeddings, int embedding_dim) {
    gather_embedding(index, embeddings, out, embedding_dim);
}
