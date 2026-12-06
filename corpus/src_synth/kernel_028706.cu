// task: Batched element-wise bitwise OR for int8 embedding vectors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_out[out] - output embeddings, d_in1[in] - first input embeddings, d_in2[in] - second input embeddings, n_embeddings[int] - number of embeddings, embedding_size[int] - size of each embedding
// bounds: n_embeddings > 0 && embedding_size > 0
// launch: (n_embeddings + 255) / 256, 256

__device__ __forceinline__ void bitwise_or_int8(const int8_t* in1, const int8_t* in2, int8_t* out, int32_t size) {
    for (int i = 0; i < size; ++i) {
        out[i] = in1[i] | in2[i];
    }
}

extern "C" __global__ void kernel_entry(int8_t* d_out, const int8_t* d_in1, const int8_t* d_in2, int32_t n_embeddings, int32_t embedding_size) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_embeddings) {
        bitwise_or_int8(&d_in1[idx * embedding_size], &d_in2[idx * embedding_size], &d_out[idx * embedding_size], embedding_size);
    }
}
