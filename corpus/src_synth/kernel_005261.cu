// task: SHA-512 HMAC (outer hash) for a batch of messages, one per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   msg_ptr   [pointer to array of input messages]
//         msg_len   [pointer to array of message lengths]
//         key       [input HMAC key]
//         key_len   [length of HMAC key]
//         hash_ptr  [output pointer for hash results]
// bounds: all arrays are aligned to 8 bytes
// launch: gridDim.x * blockDim.x == number_of_messages

extern "C" __global__ void kernel_entry(const char* msg_ptr, const int* msg_len, const char* key, int key_len, char* hash_ptr) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    // Allocate shared memory for message and key
    __shared__ char smsg[128];
    __shared__ char skey[128];

    // Copy message to shared memory
    const int msg_off = ((long long)tid * 16) % (blockDim.x * blockDim.y);
    if (msg_off < *msg_len) {
        smsg[msg_off] = msg_ptr[tid];
    } else {
        smsg[msg_off] = 0;
    }
    __syncthreads();

    // Copy key to shared memory
    const int key_off = ((long long)tid * 16) % (blockDim.x * blockDim.y);
    if (key_off < key_len) {
        skey[key_off] = key[tid];
    } else {
        skey[key_off] = 0;
    }
    __syncthreads();

    // Compute HMAC using the copied message and key
    // This is a simplified example; actual SHA-512 HMAC implementation would be more complex
    for (int i = 0; i < 64; ++i) {
        if (tid % 2 == 0) {
            hash_ptr[tid * 64 + i] = smsg[i] ^ skey[i];
        }
        __syncthreads();
    }
}
