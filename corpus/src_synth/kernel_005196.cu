// task: SHA-256 hash, N messages per grid, each thread processes one block of its message.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   msg_ptr - pointer to messages, msg_len - length of each message in bytes, hash_out - output buffer for hashes
// bounds: msg_ptr is aligned to 256 bytes, msg_len is a multiple of 64 bytes, msg_len <= 512 bytes, hash_out has enough space for N * 32 bytes
// launch: N messages per grid, each block processes one message

extern "C" __global__ void kernel_entry(char* msg_ptr, int msg_len, char* hash_out) {
    extern __shared__ char shared_msg[];
    char* my_msg = shared_msg;

    // Copy the message to shared memory
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < msg_len) {
        my_msg[idx] = msg_ptr[idx];
    }

    // Simple SHA-256 hash calculation for demonstration purposes
    // This is a simplified version and not a complete SHA-256 implementation
    unsigned int hash[8] = {0};
    for (int i = 0; i < msg_len; ++i) {
        hash[i % 8] += my_msg[i];
    }
    __syncthreads(); // Removed

    // Store the result in global memory
    if (idx < 32) {
        hash_out[blockIdx.x * 32 + idx] = hash[idx / 4] >> (8 * (idx % 4));
    }
}
