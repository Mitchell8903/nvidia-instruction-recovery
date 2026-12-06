// task: BLAKE3 hash, using shared memory for intermediate chaining values.
// injection_type: raw_data_race

#include <cuda_runtime.h>
#define CHAIN_SIZE 8

extern "C" __global__ void kernel_entry(const unsigned char* input, size_t input_size, unsigned int* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_threads = gridDim.x * blockDim.x;

    __shared__ unsigned int shared_chain[CHAIN_SIZE];

    if (bid < input_size / sizeof(unsigned int)) {
        unsigned int data = ((const unsigned int*)input)[bid];
        for (int i = 0; i < CHAIN_SIZE; ++i) {
            shared_chain[i] = data;
        }
        // Removed __syncthreads()

        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            if (tid < i) {
                unsigned int a = shared_chain[tid];
                unsigned int b = shared_chain[tid + i];
                // Simple hash function for demonstration
                shared_chain[tid] = a ^ b;
            }
            __syncthreads();
        }

        if (tid == 0) {
            output[bid] = shared_chain[0];
        }
    }
}
