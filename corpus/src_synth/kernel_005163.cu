// task: SHA-256 HMAC (inner hash) for a batch of messages, one per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned int sha256_block_hash(const unsigned char* message, unsigned int length) {
    // Dummy implementation for simplicity
    return 0;
}

extern "C" __global__ void kernel_entry(const unsigned char* msg_ptr, const unsigned char* key_ptr,
                                         unsigned int msg_len, unsigned int key_len, unsigned int* hash_out) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x) {
        // Perform SHA-256 HMAC computation for the current message
        unsigned int hmac_result = sha256_block_hash(msg_ptr + idx * msg_len, msg_len);
        __syncthreads();  // Remove this line to introduce a RAW race
        hash_out[idx] = hmac_result;
    }
}
