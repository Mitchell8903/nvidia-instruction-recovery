// task: SHA-512 hash, input message as `unsigned char` array.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned char *message, unsigned long long message_len, unsigned char *output) {
    // args:   message - input message as unsigned char array, message_len - length of the message in bytes, output - output hash as 64-byte array
    // bounds: message_len <= 128 bytes
    // launch: one block with blockDim.x = 512 threads

    __shared__ unsigned long long sha_state[8];
    __shared__ unsigned char msg_block[128];

    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned long long global_offset = (unsigned long long)bid * blockDim.x + tid;

    // Initialize shared memory
    if (tid < 8) {
        sha_state[tid] = 0;
    }
    __syncthreads();

    // Load message block into shared memory
    if (global_offset < message_len) {
        msg_block[tid] = message[global_offset];
    } else {
        msg_block[tid] = 0;
    }
    __syncthreads();

    // SHA-512 computation here

    // Store the result in output array
    if (tid == 0) {
        for (int i = 0; i < 8; ++i) {
            output[bid * 64 + i * 8] = sha_state[i] & 0xFF;
            output[bid * 64 + i * 8 + 1] = (sha_state[i] >> 8) & 0xFF;
            output[bid * 64 + i * 8 + 2] = (sha_state[i] >> 16) & 0xFF;
            output[bid * 64 + i * 8 + 3] = (sha_state[i] >> 24) & 0xFF;
            output[bid * 64 + i * 8 + 4] = (sha_state[i] >> 32) & 0xFF;
            output[bid * 64 + i * 8 + 5] = (sha_state[i] >> 40) & 0xFF;
            output[bid * 64 + i * 8 + 6] = (sha_state[i] >> 48) & 0xFF;
            output[bid * 64 + i * 8 + 7] = (sha_state[i] >> 56) & 0xFF;
        }
    }
}
