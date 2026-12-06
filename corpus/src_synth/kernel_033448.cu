// task: Compute HKDF-Expand using HMAC-SHA256 for a 256-bit output key (fixed info, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_key: key to expand, info: additional info, output_key: where to store the expanded key
// bounds: input_key_len <= 256 bytes, info_len <= 256 bytes, output_key_len == 32 bytes (256 bits)
// launch: grid_size * block_size >= ceil(input_key_len / blockDim.x)

extern "C" __global__ void kernel_entry(const char* input_key, int input_key_len, const char* info, int info_len, char* output_key) {
    // Constants
    const int hash_output_len = 32; // SHA-256 produces 256-bit (32-byte) hash

    // Shared memory for HMAC computation
    __shared__ unsigned char shared_key[32];
    __shared__ unsigned char shared_info[256];

    // Initialize shared memory
    if (threadIdx.x < input_key_len) {
        shared_key[threadIdx.x] = input_key[threadIdx.x];
    }
    if (threadIdx.x < info_len) {
        shared_info[threadIdx.x] = info[threadIdx.x];
    }
    __syncthreads();

    // Compute HMAC-SHA256 for the given key and info
    unsigned char hmac_result[32];
    // Assume HMAC computation is done here (not provided in this snippet)

    // Expand using HKDF-Expand
    int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index < hash_output_len) {
        output_key[output_index] = hmac_result[output_index + 1]; // Out-of-bounds read
    }
}
