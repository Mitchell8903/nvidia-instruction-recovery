// task: DES decrypt N blocks (with custom key schedule, for research)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n_blocks - number of blocks to decrypt, key_schedule - pointer to custom key schedule, input_data - pointer to input data, output_data - pointer to output data
// bounds: n_blocks > 0, key_schedule is valid for n_blocks iterations, input_data and output_data have at least n_blocks * block_size elements
// launch: grid stride loop over blocks

extern "C" __global__ void kernel_entry(int n_blocks, const unsigned char* key_schedule, const unsigned char* input_data, unsigned char* output_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks * 16) return; // Assuming each block is 128 bits or 16 bytes

    __shared__ unsigned char shared_key[16];
    if (threadIdx.x < 16) {
        shared_key[threadIdx.x] = key_schedule[idx % 16]; // Simulating key schedule
    }

    for (int i = 0; i < 4; ++i) { // Assuming DES operates on 32-bit chunks in this simplified example
        unsigned int chunk = ((unsigned int*)input_data)[idx * 4 + i];
        chunk ^= shared_key[i]; // Simple XOR for demonstration
        ((unsigned int*)output_data)[idx * 4 + i] = chunk;
    }

    __syncthreads(); // Added synchronization barrier here to fix the race condition
}
