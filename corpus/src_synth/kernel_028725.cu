// task: Fused element-wise addition and L2 normalization for float embeddings
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float computeL2Norm(float* data, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += data[i] * data[i];
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* embeddings, float* norms, int batchSize, int embeddingSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize * embeddingSize) {
        int embIdx = idx % embeddingSize;
        if (threadIdx.x < embeddingSize) { // Introduce barrier divergence
            float norm = computeL2Norm(embeddings + idx, embeddingSize);
            embeddings[idx] /= norm;
            norms[embIdx] = norm;
        }
    }
}
