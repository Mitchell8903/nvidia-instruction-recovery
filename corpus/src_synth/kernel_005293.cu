// task: SHA-512 hash, N messages per grid, each thread processes one block of its message.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg_ptr: pointer to an array of messages (char*), n_messages: number of messages (int), block_size: size of each message block (int)
// bounds: msg_ptr is aligned to 64 bytes, n_messages > 0, block_size > 0
// launch: gridDim.x * blockDim.x should be at least n_messages

__device__ unsigned long long sha512_block(const char* block, int block_size) {
    // SHA-512 block processing logic here (simplified for example)
    return 0;
}

extern "C" __global__ void kernel_entry(char* msg_ptr, int n_messages, int block_size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid <= n_messages) { // Injected out-of-bounds READ
        unsigned long long result = sha512_block(msg_ptr + tid * block_size, block_size);
        // Store or use the result
    }
}
