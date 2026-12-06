// task: Batched Leaky ReLU (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data, output: output data, alpha: slope for negative values, batchSize: number of elements in batch
// bounds: input and output must have the same size, batchSize > 0
// launch: gridSize = ceil(batchSize / blockDim.x), blockSize any positive integer

__device__ float relu(float x, float alpha) {
    return x > 0 ? x : alpha * x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, float alpha, int batchSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize) {
        output[idx] = relu(input[idx], alpha); // Injected non-atomic write
        output[idx] = relu(-input[idx], alpha); // Additional write to the same address
    }
}
