// task: Compute HKDF-Extract and Expand (fused, HMAC-SHA512, outputting 256-bit key)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__
void hmac_sha512(const unsigned char* key, size_t key_len, const unsigned char* data, size_t data_len, unsigned char* out) {
    // Implement HMAC-SHA512 here using a library or custom implementation
}

extern "C" __global__
void kernel_entry(unsigned char* salt, size_t salt_len, unsigned char* ikm, size_t ikm_len, unsigned char* okm, size_t okm_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= okm_len / 32) return;

    unsigned char prk[64];
    hmac_sha512(salt, salt_len, ikm, ikm_len, prk);

    unsigned char info[] = {0}; // Derivation info
    size_t info_len = 0;
    hmac_sha512(prk, sizeof(prk), info, info_len, okm + idx * 32); // Missing __syncthreads() here
}
