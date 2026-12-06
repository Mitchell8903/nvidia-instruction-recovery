// task: Batched 1024-bit modular exponentiation with custom __device__ functions for field ops.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: Pointer to input data (1024-bit integers)
//         output_data: Pointer to output data (1024-bit integers)
//         exponent: Pointer to exponents (32-bit integers)
// bounds: input_data and output_data are at least grid_size * block_size elements
// launch: grid_size * block_size >= number of 1024-bit integers to process

extern "C" __global__ void kernel_entry(char* input_data, char* output_data, int* exponent) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long index = tid * 13; // Each 1024-bit integer takes up 13 bytes (128 bits)

    if (index >= gridDim.x * blockDim.x * 13) {
        return;
    }

    char input[13];
    char output[13] = {0}; // Initialize output to zero
    int exp = exponent[tid];

    // Load input data into shared memory
    __shared__ char shared_input[256];
    if (threadIdx.x < 13) {
        shared_input[threadIdx.x] = input_data[index + threadIdx.x];
    }
    __syncthreads();

    for (int i = 0; i < exp; ++i) {
        // Perform modular multiplication using shared memory
        char temp[13] = {0};
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            for (int j = 0; j < 13; ++j) {
                for (int k = 0; k < 13; ++k) {
                    temp[j] += shared_input[k] * input[k];
                    temp[j] %= 256;
                }
            }
        }
        // Copy result back to shared memory
        if (threadIdx.x < 13) {
            shared_input[threadIdx.x] = temp[threadIdx.x];
        }
        __syncthreads();
    }

    // Store the result in global memory
    for (int j = 0; j < 13; ++j) {
        output_data[index + j] = shared_input[j];
    }
}
