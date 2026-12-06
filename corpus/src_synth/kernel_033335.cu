// task: Compute HKDF-Extract with HMAC-SHA512 and `__ldg` for salt access
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* ikm,
    size_t ikmlen,
    const char* salt,
    char* okm,
    size_t okmlen) {

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x * gridDim.x;

    __shared__ char shared_salt[128];
    if (tid < 64 && salt != nullptr) {
        shared_salt[tid] = __ldg(salt + tid);
    }
    __syncthreads();

    // Injected barrier divergence
    if (tid < 32) { __syncthreads(); }

    for (size_t i = tid; i < okmlen; i += gsize) {
        if (i < ikmlen && i < 128) {
            okm[i] = ikm[i] ^ shared_salt[i % 64];
        } else {
            okm[i] = 0;
        }
    }
}
