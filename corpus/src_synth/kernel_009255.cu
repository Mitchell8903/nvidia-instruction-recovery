// task: Bit-vector XOR operation for genomic regions (symmetric difference).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dev_input1: pointer to the first bit-vector
//         dev_input2: pointer to the second bit-vector
//         dev_output: pointer to the output bit-vector
// bounds: both input vectors and output vector have the same size, which is a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x should be equal to the size of the bit-vectors

__device__ unsigned int xor_reduce(unsigned int x) {
    x ^= x >> 1;
    x ^= x >> 2;
    x ^= x >> 4;
    x ^= x >> 8;
    x ^= x >> 16;
    return x & 0x3F;
}

extern "C" __global__ void kernel_entry(const char *dev_input1, const char *dev_input2, char *dev_output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned int result = dev_input1[idx] ^ dev_input2[idx];
    if (threadIdx.x == 0) {
        int local_result = xor_reduce(result);
        atomicAdd((unsigned int *)dev_output + idx, local_result);
    }
    __syncthreads();
}
