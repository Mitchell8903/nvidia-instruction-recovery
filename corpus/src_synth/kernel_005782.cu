// task: RC4 decryption of a large buffer (chunked by thread block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ input,
    char* __restrict__ output,
    int* __restrict__ key,
    int length
) {
    extern __shared__ char sbox[];
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    __shared__ int i, j;
    if (threadIdx.x == 0) {
        for (int k = 0; k < 256; ++k) sbox[k] = k;
        i = j = 0;
        for (int k = 0; k < 256; ++k) {
            j = (j + sbox[k] + key[k % sizeof(key)]) & 0xFF;
            char temp = sbox[k];
            sbox[k] = sbox[j];
            sbox[j] = temp;
        }
    }
    if (threadIdx.x < 128) __syncthreads();

    for (int k = threadIdx.x; k < length; k += blockDim.x) {
        i = (i + 1) & 0xFF;
        j = (j + sbox[i]) & 0xFF;
        char temp = sbox[i];
        sbox[i] = sbox[j];
        sbox[j] = temp;
        output[k] = input[k] ^ sbox[(sbox[i] + sbox[j]) & 0xFF];
    }
}
