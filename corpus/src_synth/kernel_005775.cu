// task: RC4 decryption of a byte stream (KSA and PRGA, single thread)
// injection_type: safe

#include <cuda_runtime.h>

// args:   key: encryption key as char pointer, key_len: length of the key as int
// bounds: grid_size == 1, block_size == 1, key_len > 0
// launch: kernel launches with grid_size = 1 and block_size = 1

__device__ void KSA(char *key, int key_len) {
    char S[256];
    for (int i = 0; i < 256; ++i) {
        S[i] = i;
    }
    for (int j = 0, i = 0; j < 256; ++j) {
        i = (i + S[j] + key[j % key_len]) % 256;
        char temp = S[i];
        S[i] = S[j];
        S[j] = temp;
    }
}

__device__ void PRGA(char *key, int key_len, char *plaintext, int plaintext_len) {
    char S[256];
    for (int i = 0; i < 256; ++i) {
        S[i] = i;
    }
    for (int j = 0, i = 0; j < 256; ++j) {
        i = (i + S[j] + key[j % key_len]) % 256;
        char temp = S[i];
        S[i] = S[j];
        S[j] = temp;
    }
    for (int i = 0, j = 0, k = 0; k < plaintext_len; ++k) {
        i = (i + 1) % 256;
        j = (j + S[i]) % 256;
        char temp = S[i];
        S[i] = S[j];
        S[j] = temp;
        plaintext[k] ^= S[(S[i] + S[j]) % 256];
    }
}

extern "C" __global__ void kernel_entry(char *key, int key_len, char *plaintext, int plaintext_len) {
    KSA(key, key_len);
    PRGA(key, key_len, plaintext, plaintext_len);
}
