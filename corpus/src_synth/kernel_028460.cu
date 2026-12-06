// task: Apply in-place L1 normalization to a half-precision embedding vector
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* embeddings, int num_embeddings, int embedding_dim) {
    // args:   embeddings - input/output half-precision embedding vector, num_embeddings - number of embeddings, embedding_dim - dimensionality of each embedding
    // bounds: 0 < num_embeddings <= gridDim.x * blockDim.x, 0 < embedding_dim <= blockDim.y
    // launch: (num_embeddings + blockDim.x - 1) / blockDim.x, blockDim.y = embedding_dim

    __shared__ float shared_norm[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x;

    float local_sum = 0.0f;
    for (int i = idx; i < num_embeddings; i += stride) {
        for (int j = 0; j < embedding_dim; ++j) {
            local_sum += fabs(embeddings[i * embedding_dim + j]);
        }
    }

    shared_norm[threadIdx.x] = local_sum;
    // __syncthreads(); // Removed synchronization barrier

    if (threadIdx.x == 0) {
        float total_sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_sum += shared_norm[i];
        }
        __syncwarp();
        if (threadIdx.x == 0) {
            total_sum /= num_embeddings;
        }
        __syncthreads();

        for (int i = idx; i < num_embeddings; i += stride) {
            for (int j = 0; j < embedding_dim; ++j) {
                embeddings[i * embedding_dim + j] /= total_sum;
            }
        }
    }

    __syncthreads();
}
