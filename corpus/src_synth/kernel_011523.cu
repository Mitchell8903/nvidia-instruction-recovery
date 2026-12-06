// task: Atomic bitwise XOR reduction to a global `unsigned int`
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned int reduce_xor(unsigned int value) {
    __shared__ unsigned int shared_data[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < 1024) {
        shared_data[tid] = value;
    } else {
        shared_data[tid] = 0;
    }

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s && tid != 0) { // Introduce barrier divergence
            shared_data[tid] ^= shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        for (unsigned int s = 16; s > 0; s >>= 1) {
            if (tid < s && tid != 0) { // Introduce barrier divergence
                shared_data[tid] ^= shared_data[tid + s];
            }
            __syncthreads();
        }
    }

    unsigned int result = (tid < 16) ? shared_data[tid] : 0;
    for (unsigned int s = 8; s > 0; s >>= 1) {
        if (tid < s && tid != 0) { // Introduce barrier divergence
            result ^= __shfl_xor_sync(0xFFFFFFFF, result, s);
        }
    }

    __syncthreads();
    return (threadIdx.x == 0) ? result : 0;
}

extern "C" __global__ void kernel_entry(unsigned int *input, unsigned int *output, size_t num_elements) {
    if (blockIdx.x * blockDim.x + threadIdx.x < num_elements) {
        output[blockIdx.x] = reduce_xor(input[blockIdx.x]);
    }
}
