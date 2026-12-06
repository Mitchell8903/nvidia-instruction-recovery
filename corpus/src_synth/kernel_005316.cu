// task: SHA-512 hash, for messages up to 111 bytes processed directly in registers.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg: input message, len: message length (in bytes)
// bounds: 0 <= len <= 111
// launch: at least one block with one thread

__device__ unsigned long long sha512_hash_block(const char* msg, int len) {
    // SHA-512 implementation goes here
    // This is a simplified example
    unsigned long long hash = 0;
    for (int i = 0; i < len; ++i) {
        hash += msg[i];
    }
    return hash;
}

extern "C" __global__ void kernel_entry(const char* msg, int len, unsigned long long* output) {
    *output = sha512_hash_block(msg, len);
}
