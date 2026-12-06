// task: Normalize float vectors to unit length.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int vector_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vector_size) return;

    __shared__ float shared_vector[256];
    shared_vector[threadIdx.x] = input[idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        sum += shared_vector[i] * shared_vector[i];
    }
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) __syncthreads();

    if (threadIdx.x == 0) {
        float norm = sqrtf(sum);
        if (norm != 0.0f) {
            for (int j = 0; j < blockDim.x; ++j) {
                output[blockIdx.x * blockDim.x + j] = shared_vector[j] / norm;
            }
        } else {
            for (int j = 0; j < blockDim.x; ++j) {
                output[blockIdx.x * blockDim.x + j] = 1.0f / float(blockDim.x);
            }
        }
    }
}
