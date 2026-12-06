// task: Generate 384-bit random nonce for ECDH using AES-CTR DRBG (global memory, single thread)
// injection_type: oob_write

#include <cuda_runtime.h>

#define NONCE_SIZE 48

__device__ void aes_ctr_drbg(unsigned char *nonce, unsigned int ctr[3]) {
    static const unsigned char key[NONCE_SIZE] = { /* AES-CTR DRBG key */ };
    unsigned char block[NONCE_SIZE];

    for (int i = 0; i < NONCE_SIZE / sizeof(ctr); ++i) {
        block[i * sizeof(ctr)] = ctr[i];
    }

    // Simulate AES encryption (replace with actual AES-CTR implementation)
    __builtin_memcpy(nonce, key, NONCE_SIZE);

    for (int i = 0; i < NONCE_SIZE / sizeof(ctr); ++i) {
        unsigned int *ctr_ptr = (unsigned int *)&block[i * sizeof(ctr)];
        *ctr_ptr += ctr[i];
        // Simulate AES encryption
        __builtin_memcpy(nonce + i * sizeof(ctr), key, sizeof(ctr));
    }
}

extern "C" __global__ void kernel_entry(unsigned char *nonce_output) {
    unsigned int ctr[3] = {0, 1, 2}; // Initial counter values

    aes_ctr_drbg(nonce_output, ctr);
}
