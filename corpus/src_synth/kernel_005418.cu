// task: Keccak-256 hash N variable-length messages, one message per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg: input messages (char*), lengths: message lengths (int*), n: number of messages (int)
// bounds: each message length is <= 512 bytes, n > 0
// launch: gridDim.x = ceil(n / blockDim.x)

__device__ void pad_message(char *msg, int msg_len) {
    if (msg_len < 64) {
        msg[msg_len++] = 0x80;
        for (; msg_len < 56; ++msg_len)
            msg[msg_len] = 0x00;
        *(unsigned long long *)(msg + 56) = ((unsigned long long)msg_len << 3);
    } else {
        msg[msg_len++] = 0x80;
        for (; msg_len < 128; ++msg_len)
            msg[msg_len] = 0x00;
        *(unsigned long long *)(msg + 64) = ((unsigned long long)msg_len << 3);
    }
}

__device__ unsigned int keccak_f(unsigned int a[25]) {
    // Keccak-f permutation implementation here
    // This is a simplified version of the function for demonstration purposes
    // Full implementation can be found in official Keccak specifications
    return a[0];
}

extern "C" __global__ void kernel_entry(char *msg, int *lengths, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int msg_len = lengths[i];
    char padded_msg[64] __shared__;
    for (int j = 0; j < msg_len && j < 64; ++j) {
        padded_msg[j] = msg[i * 512 + j];
    }
    pad_message(padded_msg, msg_len);

    unsigned int state[25];
    for (int i = 0; i < 25; ++i)
        state[i] = keccak_f(state);

    // Introduce WAW data race by replacing atomic with non-atomic write
    state[0] = msg_len;  // Non-atomic write causing WAW race

    // Output the result if needed
}
