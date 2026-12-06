// task: RC4 encryption using `unsigned char` array
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned char *key, // Pointer to the key array
    int key_length,     // Length of the key
    unsigned char *plaintext, // Pointer to the plaintext array
    unsigned char *ciphertext, // Pointer to the ciphertext array
    int data_length     // Length of the data
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= data_length) return;

    __shared__ unsigned char s[256];
    __shared__ unsigned char t[256];

    int i = 0, j = 0;
    for (int k = 0; k < 256; k++) {
        s[k] = k;
        t[k] = key[k % key_length];
    }

    // Removed __syncthreads() here

    for (int k = 0; k < 256; k++) {
        i = (i + s[k] + t[k]) % 256;
        unsigned char temp = s[i];
        s[i] = s[j];
        s[j] = temp;
        j = (j + s[k]) % 256;
    }

    __syncthreads();

    int k = 0;
    i = 0;
    j = 0;
    unsigned char keystream = 0;

    for (; idx < data_length; idx += blockDim.x * gridDim.x) {
        i = (i + 1) % 256;
        j = (j + s[i]) % 256;
        unsigned char temp = s[i];
        s[i] = s[j];
        s[j] = temp;

        keystream = s[(s[i] + s[j]) % 256];
        ciphertext[idx] = plaintext[idx] ^ keystream;
    }
}
