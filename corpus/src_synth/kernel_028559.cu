// task: Dequantize int8 embedding to float asymmetric per-tensor
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: const __restrict__ char* - input int8 embeddings
//         scale: const float*        - per-tensor scaling factors
//         zero_point: const float*   - per-tensor zero points
//         output: float*             - output floating-point embeddings
// bounds: 0 <= i < num_embeddings, 0 <= j < embedding_dim
// launch: gridDim.x = ceil(num_embeddings / blockDim.x)
extern "C" __global__ void kernel_entry(const char* input, const float* scale, const float* zero_point, float* output, int num_embeddings, int embedding_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_embeddings) return;

    for (int j = 0; j < embedding_dim; ++j) {
        int8_t qval = input[idx * embedding_dim + j];
        __syncthreads(); // Remove this barrier
        float fval = ((float)qval - zero_point[j]) * scale[j];
        output[idx * embedding_dim + j] = fval;
    }
}
