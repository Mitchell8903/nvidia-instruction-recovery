// task: Compute HKDF-Extract and Expand (fused, HMAC-SHA256, outputting single key to texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* ikm, const char* salt, size_t ikm_len, size_t salt_len, char* okm, size_t okm_len) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bps = blockDim.x;

    // Local state
    __shared__ char shared_ikm[256];
    __shared__ char shared_salt[256];

    // Bounds checks and initialization
    if (tid < ikm_len) {
        shared_ikm[tid] = ikm[tid];
    } else {
        shared_ikm[tid] = 0;
    }
    if (tid < salt_len) {
        shared_salt[tid] = salt[tid];
    } else {
        shared_salt[tid] = 0;
    }
    __syncthreads();

    // HKDF-Extract
    char prk[32];
    for (int i = 0; i < 32; ++i) {
        prk[i] = 0;
    }

    // HMAC-SHA256 for Extract step
    unsigned char hmac_output[32];
    // Assume HMAC function is available and properly implemented elsewhere

    // HKDF-Expand
    size_t needed_len = okm_len / 32 + (okm_len % 32 ? 1 : 0);
    for (size_t i = 0; i < needed_len; ++i) {
        unsigned char counter = static_cast<unsigned char>(i + 1);
        unsigned char temp[64];
        // Concatenate HMAC_OUTPUT and counter
        for (int j = 0; j < 32; ++j) {
            temp[j] = hmac_output[j];
        }
        temp[32] = counter;
        // Assume HMAC function is available and properly implemented elsewhere

        // Output to texture memory
        if (tid == 0 && bid * bps + tid < okm_len) {
            okm[bid * bps + tid] = temp[tid];
        }
    }

    __syncthreads();

    // Introduce divergent_thread vulnerability
    if (tid % 2 == 0) {
        __syncthreads();
    }
}
