// task: Compute HKDF-Extract and Expand (fused, HMAC-SHA256, shared memory for state)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* input_key,
    size_t key_len,
    const char* salt,
    size_t salt_len,
    char* output_prk,
    size_t prk_len,
    const char* info,
    size_t info_len,
    char* output_okm,
    size_t okm_len
) {
    // Implement HKDF-Extract and Expand here using shared memory for state
    __syncthreads();  // Remove this to introduce a raw data race
}
