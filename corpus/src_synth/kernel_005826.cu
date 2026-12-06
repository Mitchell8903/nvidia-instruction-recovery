// task: Generic padding scheme application (PKCS7, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data
// bounds: input size is a multiple of block size
// launch: grid-stride loop, input size must be a multiple of blockDim.x

__device__ int pkcs7_pad_length(int len) {
    return (len % 16 == 0) ? 0 : 16 - (len % 16);
}

extern "C" __global__ void kernel_entry(char* input, int input_size) {
    const int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= input_size) return;

    int pad_len = pkcs7_pad_length(input_size - block_id - 1);
    // Missing __syncthreads() here
    input[block_id] += pad_len;
}
