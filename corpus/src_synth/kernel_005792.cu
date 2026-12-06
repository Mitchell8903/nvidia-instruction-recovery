// task: Blowfish F-function computation (shared S-box lookups)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input 32-bit value, sbox - base address of shared S-box
// bounds: x must be a valid 32-bit integer, sbox points to a properly initialized shared memory array of size at least 256*4 bytes
// launch: 1 block with 256 threads

__device__ unsigned int blowfish_f(unsigned int x, const __shared__ unsigned int *sbox) {
    unsigned int a = (x >> 24) & 0xFF;
    unsigned int b = (x >> 16) & 0xFF;
    unsigned int c = (x >> 8) & 0xFF;
    unsigned int d = x & 0xFF;

    unsigned int y0 = sbox[a];
    __syncthreads(); // Added synchronization barrier
    unsigned int y1 = sbox[b + 256];
    unsigned int y2 = sbox[c + 512];
    unsigned int y3 = sbox[d + 768];

    return (y0 ^ y1) ^ (y2 ^ y3);
}

extern "C" __global__ void kernel_entry(unsigned int *input, unsigned int *output, const __shared__ unsigned int *sbox) {
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;

    if (idx < blockDim.x * gridDim.x) {
        output[idx] = blowfish_f(input[idx], sbox);
    }
}
