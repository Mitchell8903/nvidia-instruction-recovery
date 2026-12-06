// task: Compute element-wise sigmoid on sum of two float embedding vectors
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   emb1: first input embedding vector
//         emb2: second input embedding vector
//         output: output vector to store the result
// bounds: emb1, emb2, and output have the same size, at least 1 element
// launch: grid-stride loop required

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float* emb1, const float* emb2, float* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) return;

    // Inject WAW data race by removing the atomic operation
    output[index] = sigmoid(emb1[index] + emb2[index]);
}
