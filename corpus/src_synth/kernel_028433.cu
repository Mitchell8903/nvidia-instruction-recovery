// task: Compute float cosine similarity between two embedding vectors (cos_sim = dot(A,B) / (norm(A)*norm(B)))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    // Remove the if (threadIdx.x == 0) guard
    atomicExch(C + idx, 0.0f);

    float dot_product = 0.0f;
    float norm_A = 0.0f;
    float norm_B = 0.0f;

    // Compute dot product and norms
    for (int i = 0; i < size; ++i) {
        dot_product += A[idx * size + i] * B[idx * size + i];
        norm_A += A[idx * size + i] * A[idx * size + i];
        norm_B += B[idx * size + i] * B[idx * size + i];
    }

    // Compute cosine similarity
    C[idx] = dot_product / (sqrtf(norm_A) * sqrtf(norm_B));
}
