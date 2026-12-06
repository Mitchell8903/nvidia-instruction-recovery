// task: Quantize float embedding to int4 symmetric per-tensor
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* embeddings - input embeddings, size [num_embeddings]
//         int* quantized - output quantized values, size [num_embeddings]
//         int num_embeddings - number of embeddings to process
// bounds: num_embeddings > 0
// launch: (num_embeddings + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* embeddings, int* quantized, int num_embeddings) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    float embedding = embeddings[idx];
    int8_t quantized_val = static_cast<int8_t>((embedding + 127.5f) / 0.5f);
    if (threadIdx.x < blockDim.x - 1) {
        __syncthreads();
    }
    quantized[idx] = quantized_val;
}
