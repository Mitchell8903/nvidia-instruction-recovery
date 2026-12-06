// task: MD5 hash a batch of 512-bit blocks, one block per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input data in 512-bit blocks, block_size - number of blocks
// bounds: data is aligned to 64 bytes, block_size > 0
// launch: block_size * 512 bits should not exceed device memory

__device__ __forceinline__ unsigned int rotl(unsigned int x, int c) {
    return (x << c) | (x >> (32 - c));
}

__device__ __forceinline__ unsigned int ff(unsigned int b, unsigned int c, unsigned int d, unsigned int a, unsigned int x, unsigned int s, unsigned int ac) {
    return (a + rotl(b ^ c ^ d, s)) + x + ac;
}

__device__ __forceinline__ unsigned int gg(unsigned int b, unsigned int c, unsigned int d, unsigned int a, unsigned int x, unsigned int s, unsigned int ac) {
    return (a + rotl((b & c) | (~b & d), s)) + x + ac;
}

__device__ __forceinline__ unsigned int hh(unsigned int b, unsigned int c, unsigned int d, unsigned int a, unsigned int x, unsigned int s, unsigned int ac) {
    return (a + rotl((b ^ c ^ d), s)) + x + ac;
}

__device__ __forceinline__ unsigned int ii(unsigned int b, unsigned int c, unsigned int d, unsigned int a, unsigned int x, unsigned int s, unsigned int ac) {
    return (a + rotl((c & b) | (~c & d), s)) + x + ac;
}

extern "C" __global__ void kernel_entry(char* data, int block_size) {
    __shared__ unsigned int s[16];

    unsigned long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= block_size) return;

    unsigned char *block = reinterpret_cast<unsigned char*>(&data[index * 64]);

    // Initialize hash values
    unsigned int h0 = 0x67452301;
    unsigned int h1 = 0xEFCDAB89;
    unsigned int h2 = 0x98BADCFE;
    unsigned int h3 = 0x10325476;

    // Convert block to 32-bit words
    for (int i = 0; i < 16; ++i) {
        s[i] = *reinterpret_cast<unsigned int*>(&block[i * 4]);
    }

    // First round
    h0 = ff(h0, h1, h2, h3, s[0], 7, 0xd76aa478);
    h1 = ff(h1, h2, h3, h0, s[1], 12, 0xe8c7b756);
    h2 = ff(h2, h3, h0, h1, s[2], 17, 0x242070db);
    h3 = ff(h3, h0, h1, h2, s[3], 22, 0xc1bdceee);
    h0 = ff(h0, h1, h2, h3, s[4], 7, 0xf57c0faf);
    h1 = ff(h1, h2, h3, h0, s[5], 12, 0x4787c62a);
    h2 = ff(h2, h3, h0, h1, s[6], 17, 0xa8304613);
    h3 = ff(h3, h0, h1, h2, s[7], 22, 0xfd469501);
    h0 = ff(h0, h1, h2, h3, s[8], 7, 0x698098d8);
    h1 = ff(h1, h2, h3, h0, s[9], 12, 0x8b4c8dbb);
    h2 = ff(h2, h3, h0, h1, s[10], 17, 0xfbefc68d);
    h3 = ff(h3, h0, h1, h2, s[11], 23, 0x4a7484aa);

    // Second round
    h0 = gg(h0, h1, h2, h3, s[12], 6, 0xd8d7d351);
    h1 = gg(h1, h2, h3, h0, s[13], 10, 0x24b8c67b);
    h2 = gg(h2, h3, h0, h1, s[14], 15, 0xfddedcc9);
    h3 = gg(h3, h0, h1, h2, s[15], 21, 0x84c2c92e);

    // Third round
    h0 = hh(h0, h1, h2, h3, s[0], 6, 0x1a5429ab);
    h1 = hh(h1, h2, h3, h0, s[1], 10, 0x7b3c1a63);
    h2 = hh(h2, h3, h0, h1, s[2], 15, 0x6d9f3bb1);
    h3 = hh(h3, h0, h1, h2, s[3], 21, 0x5b1ebeed);

    // Fourth round
    h0 = ii(h0, h1, h2, h3, s[4], 6, 0x672fbc64);
    h1 = ii(h1, h2, h3, h0, s[5], 10, 0xfefc6b04);
    h2 = ii(h2, h3, h0, h1, s[6], 15, 0xb8e1a5a9);
    h3 = ii(h3, h0, h1, h2, s[7], 21, 0x1ec4d3b7);

    // Store result
    *reinterpret_cast<unsigned int*>(&data[index * 64]) = h0;
    *reinterpret_cast<unsigned int*>(&data[index * 64 + 4]) = h1;
    *reinterpret_cast<unsigned int*>(&data[index * 64 + 8]) = h2;
    *reinterpret_cast<unsigned int*>(&data[index * 64 + 12]) = h3;
}
