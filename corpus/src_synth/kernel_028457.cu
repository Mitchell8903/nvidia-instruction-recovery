// task: Apply in-place L2 normalization to a half-precision embedding vector
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float l2_norm(float* vec, int len) {
    float norm = 0.0f;
    for (int i = 0; i < len; ++i) {
        norm += vec[i] * vec[i];
    }
    return sqrt(norm);
}

extern "C" __global__ void kernel_entry(float* embedding, int dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;

    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += embedding[idx * dim + i] * embedding[idx * dim + i];
    }
    __syncthreads();

    float norm = sqrt(sum);
    if (norm == 0.0f) return;

    for (int i = 0; i <= dim; ++i) { // oob write here
        embedding[idx * dim + i] /= norm;
    }
}
