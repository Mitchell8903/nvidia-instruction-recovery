// task: Batched tensor reshaping for float32 (e.g., for multi-head attention)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int batch_size, int num_heads, int head_size) {
    // args:   output - pointer to the output tensor, input - pointer to the input tensor, batch_size - number of batches, num_heads - number of heads, head_size - size of each head
    // bounds: 0 <= i < batch_size, 0 <= j < num_heads, 0 <= k < head_size
    // launch: gridDim.x = (batch_size * num_heads + blockDim.x - 1) / blockDim.x

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_heads * head_size) {
        return;
    }

    long long linear_index = idx;
    int i = linear_index / (num_heads * head_size);
    int j = (linear_index % (num_heads * head_size)) / head_size;
    int k = linear_index % head_size;

    output[idx] = input[i * num_heads * head_size + j * head_size + k]; // Removed __syncthreads()
}
