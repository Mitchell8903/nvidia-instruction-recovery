// task: Generic stream cipher decryption for variable length messages
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *key_stream, char *ciphertext, char *plaintext, int key_len, int msg_len) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= msg_len) return;

    long long idx = static_cast<long long>(tid);
    char keystream_byte = key_stream[idx % key_len];
    char decrypted_byte = ciphertext[tid] ^ keystream_byte;
    plaintext[tid + 1] = decrypted_byte; // Out-of-bounds write
}
