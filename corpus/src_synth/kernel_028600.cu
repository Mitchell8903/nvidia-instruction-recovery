// task: Batched embedding lookup with gathered indices from another kernel's output
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   embeddings: [N, D] - input embeddings, N: number of embeddings, D: dimension of each embedding
//         gather_indices: [B, M] - indices to gather, B: batch size, M: number of indices per batch
//         output_embeddings: [B, M, D] - output embeddings after gathering
// bounds: N > 0, D > 0, B > 0, M > 0
// launch: B * M threads, gridDim.x = ceil(B / blockDim.x), gridDim.y = ceil(M / blockDim.y)
extern "C" __global__ void kernel_entry(const float* embeddings, const int* gather_indices, float* output_embeddings) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long base_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < gather_indices[base_idx]) {
        return;
    }

    int B = gridDim.x * blockDim.x;
    int M = gridDim.y * blockDim.y;
    int N = embeddings[0] == 0 ? 1 : ((int)embeddings - (int)embeddings[0]) / sizeof(float);
    int D = embeddings[1] == 0 ? 1 : ((int)embeddings[2] - (int)embeddings[1]) / sizeof(float);

    if (base_idx >= M || idx >= N * D) {
        return;
    }

    long long gather_index = gather_indices[base_idx];
    long long output_index = base_idx * D + (idx - gather_index);
    long long embedding_index = gather_index * D;

    if (threadIdx.x < N) {  // Injected barrier divergence
        __syncthreads();
    }

    for (int d = 0; d < D; ++d) {
        output_embeddings[output_index] = embeddings[embedding_index];
        ++output_index;
        ++embedding_index;
    }
}
