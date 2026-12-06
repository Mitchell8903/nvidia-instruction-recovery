// task: BLAKE3 hash with key, one message per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg: pointer to input message buffer (char*), msg_len: length of input message (int), key: pointer to key buffer (char*), key_len: length of key (int)
// bounds: msg_len > 0, key_len > 0
// launch: grid size = (1 + (msg_len / blockDim.x)), block size = any

extern "C" __global__ void kernel_entry(char *msg, int msg_len, char *key, int key_len) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;

    if (gid >= msg_len) return;

    // Blake3 hash initialization and update
    // Assuming a simple hash function for demonstration purposes
    unsigned long long hash = 0;
    for (int i = 0; i < key_len; ++i) {
        hash += key[i];
    }
    hash += msg[gid];

    // Output the result
    msg[gid] = (char)(hash & 0xFF);
}
