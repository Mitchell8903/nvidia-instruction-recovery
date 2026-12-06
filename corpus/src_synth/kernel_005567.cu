// task: AES-128 Inverse MixColumns using 4x4 matrix multiplication (GF(2^8))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state: input and output 4x4 matrix of bytes, key: 4x4 matrix of bytes
// bounds: grid.x * blockDim.x must be at least 16 (4x4 matrix size)
// launch: 4x4 threads per block, multiple blocks as needed

__device__ void multGF256(char a, char b, char& result) {
    result = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & (1 << i)) {
            result ^= a << i;
        }
    }
}

__device__ void invMixColumns(char* state, const char* key) {
    __shared__ char s[4 * 4];
    
    int idx = threadIdx.y * 4 + threadIdx.x;
    s[idx] = state[idx];
    __syncthreads();

    for (int i = 0; i < 4; ++i) {
        char result = 0;
        multGF256(s[i], 0xE, result);
        multGF256(s[i + 4], 0xB, result);
        multGF256(s[i + 8], 0xD, result);
        multGF256(s[i + 12], 0x9, result);
        state[i] = result; // Out-of-bounds write
    }
}

extern "C" __global__ void kernel_entry(char* state, const char* key) {
    invMixColumns(state, key);
}
