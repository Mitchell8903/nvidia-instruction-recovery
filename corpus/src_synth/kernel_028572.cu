// task: Dequantize int8 embedding to float using block-wise (group-wise) scales
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   embeddings [input, size NxK], scale_factors [input, size K], dequantized_embeddings [output, size NxK]
// bounds: N > 0, K > 0
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = arbitrary
extern "C" __global__ void kernel_entry(const int8_t* embeddings, const float* scale_factors, float* dequantized_embeddings) {
    const int N = blockDim.y * gridDim.y;
    const int K = blockDim.z;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (n < N && k < K) {
        float scale_factor = scale_factors[k];
        for (int i = 0; i <= blockDim.x; ++i) { // Change from '<' to '<='
            long long idx = n * K + k + i;
            dequantized_embeddings[idx] = static_cast<float>(embeddings[idx]) * scale_factor; // Out-of-bounds read
        }
    }

    __syncthreads();
}
