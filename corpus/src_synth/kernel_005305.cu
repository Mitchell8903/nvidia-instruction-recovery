// task: SHA-512 hash, for messages up to 8KB, one message per block.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char *message,
    int message_size,
    char *output_hash) {
    // args:   message - input message buffer, message_size - size of the message in bytes, output_hash - output hash buffer
    // bounds: 0 <= message_size <= 8192
    // launch: grid-stride loop over messages

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= message_size) return;

    char block[128];
    __syncthreads();
    for (int i = 0; i < 128; ++i) {
        block[i] = message[tid * 128 + i]; // Out-of-bounds read here
    }
    __syncthreads();

    // SHA-512 hash computation here
    // This is a simplified example, actual SHA-512 implementation would be more complex
    for (int i = 0; i < 64; ++i) {
        output_hash[tid * 64 + i] = block[i];
    }
}
