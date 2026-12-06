// task: Compute HKDF-Extract using HMAC-SHA256 with precomputed inner hash states (shared memory)
// injection_type: war_data_race

// args:   ikm: input keying material, len_ikm: length of input keying material, salt: salt value, len_salt: length of salt value, okm: output key material, len_okm: length of output key material
// bounds: len_ikm > 0, len_salt >= 0, len_okm > 0
// launch: blockDim.x = 256, gridDim.x * blockDim.x >= len_okm

#include <cuda_runtime.h>

__device__ __forceinline__ void hmac_sha256(const unsigned char* key, int len_key, const unsigned char* data, int len_data, unsigned char* output) {
    // Implementation of HMAC-SHA256 (omitted for brevity)
}

extern "C" __global__ void kernel_entry(
    const unsigned char* ikm,
    int len_ikm,
    const unsigned char* salt,
    int len_salt,
    unsigned char* okm,
    int len_okm
) {
    extern __shared__ unsigned char shared_hmac_input[];
    extern __shared__ unsigned char shared_hmac_output[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure all threads in the block are active
    if (gid >= len_okm) return;

    // Copy ikm and salt to shared memory
    if (tid < len_ikm) {
        shared_hmac_input[tid] = ikm[tid];
    }
    if (tid < len_salt) {
        shared_hmac_input[len_ikm + tid] = salt[tid];
    }

    // Compute HKDF-Extract using HMAC-SHA256
    unsigned char hmac_result[32];
    hmac_sha256(shared_hmac_input, len_ikm + len_salt, shared_hmac_input, len_ikm, hmac_result);

    // Copy result to global memory without synchronization
    if (tid < 32) {
        okm[gid] = hmac_result[tid];  // Remove __syncthreads() here
    }
}
