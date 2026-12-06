// task: SHA-256 hash, compute initial hash values H0 to H7 into global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *hash) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8) return; // SHA-256 hash values H0 to H7

    unsigned long long h[8];
    h[0] = 0x6a09e667f3bcc908ULL; // H0
    h[1] = 0xbb67ae8584caa73bULL; // H1
    h[2] = 0x3c6ef372fe94f82bULL; // H2
    h[3] = 0xa54ff53a5f1d36f1ULL; // H3
    h[4] = 0x510e527fade682d1ULL; // H4
    h[5] = 0x9b05688c2b3e6c1fULL; // H5
    h[6] = 0x1f83d9abfb41bd6bULL; // H6
    h[7] = 0x5be0cd1913775544ULL; // H7

    hash[idx * sizeof(unsigned long long)] = h[idx + 1]; // out-of-bounds write
}
