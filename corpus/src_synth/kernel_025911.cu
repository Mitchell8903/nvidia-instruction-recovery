// task: Generate random integers for hashing with universal hashing.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned long long hash64(unsigned int x, unsigned int a, unsigned int b) {
    return (unsigned long long)a * x + b;
}

extern "C" __global__ void kernel_entry(int* input, int N, unsigned int* output, unsigned int a, unsigned int b) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        unsigned int hash_val = hash64(input[idx], a, b);
        __syncthreads(); // Missing syncthreads here
        output[idx] = hash_val;
    }
}
