// task: Convert state vector indices to Gray code (int, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: int* - input state vector; output: int* - output Gray coded vector; size: int - size of the vector
// bounds: size > 0
// launch: grid-stride loop, block size can be any positive integer

__device__ int to_gray(int n) {
    return n ^ (n >> 1);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (idx < size) {
        output[idx] = to_gray(input[idx]);
    }
}
