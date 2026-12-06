// task: RIPEMD-160 full message hash, one message per block.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   msg (char*): input message; len (int): message length in bytes; digest (unsigned char*): output RIPEMD-160 digest
// bounds: msg and digest must be aligned to 4 bytes; len >= 0
// launch: grid-stride loop, handle any positive block size

__device__ unsigned int rol(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ void sha1_transform(unsigned int* state, const unsigned char* data) {
    // RIPEMD-160 specific logic here
}

extern "C" __global__ void kernel_entry(char* msg, int len, unsigned char* digest) {
    extern __shared__ unsigned char shared_data[];

    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < len) {
        shared_data[threadIdx.x] = msg[globalIdx];
    } else {
        shared_data[threadIdx.x] = 0;
    }

    // Remove the synchronization barrier here to introduce a WAR race
    unsigned int state[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    for (int i = 0; i < len / 64; ++i) {
        sha1_transform(state, shared_data + i * 64);
    }

    if (threadIdx.x == 0) {
        digest[blockIdx.x * 20] = state[0];
        digest[blockIdx.x * 20 + 1] = state[1];
        digest[blockIdx.x * 20 + 2] = state[2];
        digest[blockIdx.x * 20 + 3] = state[3];
        digest[blockIdx.x * 20 + 4] = state[4];
    }
}
