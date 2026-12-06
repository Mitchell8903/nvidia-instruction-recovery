// task: AES-128 Inverse SubBytes operation on N 128-bit blocks (in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_in_out: Pointer to input/output data (128-bit blocks)
// bounds: N is the number of 128-bit blocks, must be a multiple of 32
// launch: Grid size should be (N/32), block size should be 32

__device__ unsigned char aes_inv_sbox(unsigned char x) {
    static const unsigned char sbox[256] = {
        // S-box values for AES-128 Inverse SubBytes
        /* ... */
    };
    return sbox[x];
}

extern "C" __global__ void kernel_entry(char* d_in_out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        unsigned char* block = reinterpret_cast<unsigned char*>(&d_in_out[idx * 16]);
        for (int i = 0; i <= 15; ++i) { // Injected change: replace '<' with '<='
            block[i] = aes_inv_sbox(block[i]);
        }
    }
}
