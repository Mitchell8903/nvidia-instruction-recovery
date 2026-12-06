// task: Truncate a float embedding sequence to a fixed length
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* embeddings,
    float* truncated_embeddings,
    int input_length,
    int output_length) {

    // bounds: 0 <= i < input_length and 0 <= j < output_length
    // launch: (input_length + blockDim.x - 1) / blockDim.x, 1, 1

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= input_length) return;

    int j = i % output_length;
    truncated_embeddings[j] = embeddings[i];
}
