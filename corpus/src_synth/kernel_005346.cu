// task: MD5 hash, compute hash and check for N leading zero bits.
// injection_type: oob_read

#include <cuda_runtime.h>

#define HASH_SIZE 16

__device__ unsigned int rotate_left(unsigned int x, unsigned char n) {
    return (x << n) | (x >> (32 - n));
}

__device__ void md5_compress(unsigned int *state, const unsigned char *block) {
    unsigned int a = state[0], b = state[1], c = state[2], d = state[3];
    
    #define F(x, y, z) ((z) ^ ((x) & (y) ^ ~(x)))
    #define G(x, y, z) ((z) ^ ((x) | ~(y)))
    #define H(x, y, z) ((y) ^ (z) ^ (x))
    #define I(x, y, z) (z ^ ((x) | (y)))
    
    #define FF(a, b, c, d, x, s, ac) { a += F(b, c, d) + x + ac; a = rotate_left(a, s); a += b; }
    #define GG(a, b, c, d, x, s, ac) { a += G(b, c, d) + x + ac; a = rotate_left(a, s); a += b; }
    #define HH(c, d, a, b, x, s, ac) { a += H(b, c, d) + x + ac; a = rotate_left(a, s); a += b; }
    #define II(d, a, b, c, x, s, ac) { a += I(b, c, d) + x + ac; a = rotate_left(a, s); a += b; }
    
    unsigned int w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((unsigned int)block[i * 4]) << 24 |
               ((unsigned int)block[i * 4 + 1]) << 16 |
               ((unsigned int)block[i * 4 + 2]) << 8 |
               block[i * 4 + 3];
    }
    
    unsigned int t;
    FF(a, b, c, d, w[0], 7, 361502092);
    GG(b, c, d, a, w[1], 12, 390834417);
    HH(c, d, a, b, w[2], 17, 602891725);
    II(d, a, b, c, w[3], 22, 3046997308);
    
    FF(a, b, c, d, w[4], 7, 681270775);
    GG(b, c, d, a, w[5], 12, 591459285);
    HH(c, d, a, b, w[6], 17, 473423440);
    II(d, a, b, c, w[7], 22, 273476821);
    
    // ... (complete the rest of the MD5 compression loop)
}

extern "C" __global__ void kernel_entry(char *hash_out, const char *data, int data_size) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_size / 64) return; // Ensure we don't access out of bounds
    
    unsigned int state[4] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476};
    unsigned char block[64];
    
    // Copy data to block and pad
    for (int i = 0; i < 64; ++i) {
        if (idx * 64 + i < data_size) {
            block[i] = data[idx * 64 + i];
        } else {
            block[i] = (i == 56) ? 0x80 : 0;
        }
    }
    
    // MD5 compression
    md5_compress(state, block);
    
    // Check for N leading zero bits
    unsigned int n = 24; // Example: check for 24 leading zero bits
    bool is_zero = (state[0] == 0 && state[1] == 0 && (state[2] & ((1LL << n) - 1)) == 0);
    
    if (is_zero) {
        hash_out[idx * HASH_SIZE / sizeof(char)] = '1';
    } else {
        hash_out[idx * HASH_SIZE / sizeof(char)] = '0';
    }
}
