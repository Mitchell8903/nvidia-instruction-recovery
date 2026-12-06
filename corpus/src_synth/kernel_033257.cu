// task: Compute HKDF-Expand using HMAC-SHA512 for a 512-bit output key (fixed info)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define HKDF_EXPAND_OUTPUT_LEN 64

extern "C" __global__ void kernel_entry(
    const unsigned char *input_key, 
    size_t input_len, 
    const unsigned char *salt, 
    size_t salt_len,
    const unsigned char *info, 
    size_t info_len,
    unsigned char *output_key
) {
    // HKDF-Expand using HMAC-SHA512 for a 512-bit output key (fixed info)
    // args:   input_key - input secret key, input_len - length of input key
    // bounds: input_len <= 2048, salt_len <= 255, info_len <= 2048
    // launch: grid stride loop with block size up to 128

    unsigned char hash[64];
    unsigned char counter = 1;
    unsigned int hash_idx;

    for (hash_idx = 0; hash_idx < HKDF_EXPAND_OUTPUT_LEN; ++hash_idx) {
        __device__ void hmac_sha512(const unsigned char *key, size_t key_len, const unsigned char *data, size_t data_len, unsigned char *output);

        if (hash_idx == 0) {
            hmac_sha512(salt, salt_len, input_key, input_len, hash);
        } else {
            hmac_sha512(input_key, input_len, hash, 64, hash);
        }

        output_key[hash_idx] = hash[hash_idx % 64]; // Removed __syncthreads()
    }
}

__device__ void hmac_sha512(const unsigned char *key, size_t key_len, const unsigned char *data, size_t data_len, unsigned char *output) {
    // Dummy implementation for HMAC-SHA512
    // This function should be replaced with a real HMAC-SHA512 implementation
    // For the purpose of this example, it returns a zeroed output
    memset(output, 0, 64);
}
