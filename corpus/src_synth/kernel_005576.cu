// task: AES-128 CTR mode encryption N blocks (pre-calculated round keys in global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   cipher_in (input data), cipher_out (output data), round_keys (global memory of pre-calculated round keys)
// bounds: cipher_in, cipher_out must be aligned to 16 bytes; round_keys is a pointer to an array of 14 rounds of AES-128 keys
// launch: grid stride loop; 1 block per 16 bytes of input; number of blocks equals the number of 16-byte chunks in input data

extern "C" __global__ void kernel_entry(const char* cipher_in, char* cipher_out, const char* round_keys) {
    // Initialize indices
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    long long global_idx = (long long)bid * 16 + tid;

    // Load input block
    __shared__ char shared_input[16];
    if (global_idx < (*cipher_in & 0x3FFFFFFF)) {
        shared_input[tid] = cipher_in[global_idx];
    }
    __syncthreads();

    // AES-128 CTR encryption
    unsigned int counter = bid;
    for (int round = 0; round < 14; ++round) {
        shared_input[tid] ^= ((const unsigned char*)round_keys + round)[tid % 16];
        __syncthreads();
        // Simulate AES round operations here (substitute, shift, mix)
        __syncthreads();
    }

    // Store output block
    if (global_idx < (*cipher_in & 0x3FFFFFFF)) {
        cipher_out[global_idx] = shared_input[tid];
    }
}
