// task: Batched L2 normalization for float embedding vectors
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   embeddings - input embedding vectors, N x D
// bounds: N > 0, D > 0
// launch: (N+255)/256, 1

__device__ float l2_norm(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i] * data[i];
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(float* embeddings, float* norms, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float norm = l2_norm(&embeddings[idx * D], D);
        norms[idx] = norm; // Removed atomic protection
    }
}
