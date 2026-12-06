// task: Quantize float embedding to int8 with histogram-based scale (pre-computed)
// injection_type: safe

#include <cuda_runtime.h>

// args:   embeddings: input float embeddings array; scales: precomputed scale factors for each channel; output: quantized int8 embeddings array; num_embeddings: total number of embeddings; embedding_dim: dimension of each embedding; channels: number of channels in the embedding
// bounds: embeddings and scales are properly aligned; output is valid memory; 0 <= i < num_embeddings, 0 <= j < embedding_dim, 0 <= c < channels
// launch: (num_embeddings + blockDim.x - 1) / blockDim.x blocks, with at least embedding_dim threads per block

__device__ int clamp(int value, int min_value, int max_value) {
    return (value < min_value) ? min_value : ((value > max_value) ? max_value : value);
}

extern "C" __global__ void kernel_entry(float* embeddings, float* scales, char* output, int num_embeddings, int embedding_dim, int channels) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_embeddings * embedding_dim)) return;

    const int channel = idx / embedding_dim;
    const int local_idx = idx % embedding_dim;

    float value = embeddings[idx];
    float scale = scales[channel];

    char quantized_value = static_cast<char>(clamp(static_cast<int>((value * scale) + 0.5f), -128, 127));
    output[idx] = quantized_value;
}
