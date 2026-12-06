// task: Generic stream cipher encryption for variable length messages
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key: pointer to encryption key; len: number of bytes in key; msg: pointer to message; msg_len: number of bytes in message; out: pointer to output buffer
// bounds: key_len must be a multiple of 4, msg_len can vary
// launch: grid stride loop with msg_len blocks

__device__ char rotate_left(char c, int n) {
    return (c << n) | (c >> (8 - n));
}

extern "C" __global__ void kernel_entry(const char* key, int key_len, const char* msg, int msg_len, char* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= msg_len) return;

    unsigned long long key_index = (unsigned long long)idx % (unsigned long long)key_len / 4u;
    unsigned long long key_word = *(reinterpret_cast<const unsigned long long*>(key + key_index * 4));

    __syncthreads(); // Injected barrier-divergence bug

    out[idx] = msg[idx] ^ rotate_left(key_word, idx);
}
