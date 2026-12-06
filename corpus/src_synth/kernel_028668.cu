// task: Split a float embedding vector into two smaller ones
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void split_embedding(const float* input, float* output1, float* output2, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output1[idx] = input[idx]; // Remove this line
        __syncthreads();
        output2[idx] = input[idx + size / 2];
    }
}

extern "C" __global__ void kernel_entry(const float* input, float* output1, float* output2, int size) {
    split_embedding(input, output1, output2, size);
}
