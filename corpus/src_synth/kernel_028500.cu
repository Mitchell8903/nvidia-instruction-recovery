// task: Apply Swish activation to a float embedding vector (x * sigmoid(x))
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int embedding_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < embedding_size) {
        // Injected WAW data race vulnerability
        output[idx] = sigmoid(input[idx]);  // Removed the atomic write and the serialisation check
    }
}
