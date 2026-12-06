// task: SHA-256 hash, with message input from `__managed__` memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg: The input message as a byte array, len: Length of the message in bytes
// bounds: len must be non-negative and less than or equal to 2^31-1
// launch: Grid-stride loop over messages

__device__ unsigned int rotl(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ unsigned int big_endian_to_little(unsigned int value) {
    return ((value & 0xFF) << 24) | 
           ((value & 0xFF00) << 8) | 
           ((value & 0xFF0000) >> 8) | 
           ((value & 0xFF000000) >> 24);
}

__device__ void process_chunk(unsigned int* state, const unsigned char* chunk) {
    unsigned int a = state[0], b = state[1], c = state[2], d = state[3];
    unsigned int e = state[4], f = state[5], g = state[6], h = state[7];

    for (int j = 0; j < 64; ++j) {
        unsigned int k, w;
        if (j < 16) {
            w = big_endian_to_little(((const unsigned int*)chunk)[j]);
        } else {
            w = rotl(e, 7) ^ rotl(e, 18) ^ (e >> 3);
            w += ((unsigned int*)chunk)[((j - 3) & 0xF)];
        }

        if (j < 20) {
            k = big_endian_to_little(0x5A827999);
        } else if (j < 40) {
            k = big_endian_to_little(0x6ED9EBA1);
        } else if (j < 60) {
            k = big_endian_to_little(0x8F1BBCDC);
        } else {
            k = big_endian_to_little(0xCA62C1D6);
        }

        unsigned int t1 = h + rotl(e, 5) + ((e & f) ^ (~e & g)) + k + w;
        unsigned int t2 = rotl(a, 7) + ((a & b) ^ (a & c) ^ (b & c));

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

extern "C" __global__ void kernel_entry(unsigned char* msg, int len, unsigned int* hash) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= len) return;

    static __shared__ unsigned int shared_hash[8];
    shared_hash[threadIdx.x] = hash[threadIdx.x]; // Removed the if condition

    __syncthreads();

    process_chunk(shared_hash, msg + tid);

    __syncthreads();

    hash[threadIdx.x] = shared_hash[threadIdx.x]; // Removed the if condition
}
