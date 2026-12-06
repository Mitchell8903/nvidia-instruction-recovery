// task: SHA-512 full message hash, one message per block.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   msg: input message data, len: length of input message in bytes, out: output hash
// bounds: msg is aligned to 64 bytes, len is a multiple of 64
// launch: grid-stride loop over blocks

__device__ __forceinline__ unsigned long long bit_rotate_left(unsigned long long x, int n) {
    return (x << n) | (x >> (64 - n));
}

__device__ __forceinline__ void sha512_transform(long long *h, const long long *m, long long *w) {
    // SHA-512 constants
    static const unsigned long long K[80] = {
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfe9b5db68, 0xe9b5dba58189dbbc,
        0x3956c25bf34e649b, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
        0xd807aa98a3024eff, 0xe48879be5c6eef39, 0xef6ccfcf47bfe97a, 0x049bb6908dbca2a2,
        0x106aa070367dd8db, 0x19a4c116be5404e9, 0x1e376c0851414b75, 0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5771202a8d2fbee0,
        0x682e6ff3d6b2b8a3, 0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72,
        0x90befffa23631e28, 0xa4506cebde82bdee, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
        0xca273eceea2661d1, 0xcf102704427af6b5, 0xd80d9dc5a9c69566, 0xe3418acb5a2eae22,
        0xefdecd9cbf6ceee3, 0xf40e35855771202a, 0x106aa070367dd8db, 0x19a4c116be5404e9,
        0x1e376c0851414b75, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb, 0x5771202a8d2fbee0, 0x682e6ff3d6b2b8a3, 0x748f82ee5defb2fc,
        0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x90befffa23631e28
    };

    // Initialize work array with the message schedule
    for (int i = 0; i < 16; ++i) {
        w[i] = m[i];
    }
    for (int i = 16; i < 80; ++i) {
        w[i] = bit_rotate_left(w[i - 15] ^ w[i - 2] ^ w[i - 7] ^ w[i - 19], 1);
    }

    // Initialize working variables with the hash values
    long long a = h[0];
    long long b = h[1];
    long long c = h[2];
    long long d = h[3];
    long long e = h[4];
    long long f = h[5];
    long long g = h[6];
    long long h_ = h[7];

    // Perform the SHA-512 compression function
    for (int i = 0; i < 80; ++i) {
        unsigned long long t1 = h_ + bit_rotate_left(e, 14) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        unsigned long long t2 = bit_rotate_left(a, 28) + (a & b) ^ (a & c) ^ (b & c);
        h_ = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    // Add the compressed result to the hash values
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += h_;
}

extern "C" __global__ void kernel_entry(const char *msg, int len, unsigned long long *out) {
    // Each block processes one message
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Allocate shared memory for the hash values and message blocks
    __shared__ long long h[8];
    __shared__ long long m[16];

    // Initialize hash values with SHA-512 initial values
    if (threadIdx.x == 0) {
        h[0] = 0x6a09e667f3bcc908ULL;
        h[1] = 0xbb67ae8584caa73bULL;
        h[2] = 0x3c6ef372fe94f82bULL;
        h[3] = 0xa54ff53a5f1d36f1ULL;
        h[4] = 0x510e527fade682d1ULL;
        h[5] = 0x9b05688c2b3e6c1fULL;
        h[6] = 0x1f83d9abfb41bd6bULL;
        h[7] = 0x5be0cd1913775544ULL;
    }

    __syncthreads();

    // Load the message block
    int msg_idx = idx * 8;
    for (int i = 0; i < 16; ++i) {
        m[i] = ((long long)msg[msg_idx + i * 8]) << 56 |
               ((long long)msg[msg_idx + i * 8 + 1]) << 48 |
               ((long long)msg[msg_idx + i * 8 + 2]) << 40 |
               ((long long)msg[msg_idx + i * 8 + 3]) << 32 |
               ((long long)msg[msg_idx + i * 8 + 4]) << 24 |
               ((long long)msg[msg_idx + i * 8 + 5]) << 16 |
               ((long long)msg[msg_idx + i * 8 + 6]) << 8 |
               (long long)msg[msg_idx + i * 8 + 7];
    }

    __syncthreads();

    // Perform the SHA-512 transformation
    sha512_transform(h, m, m);

    __syncthreads();

    // Store the result in global memory if needed
    if (threadIdx.x == 0) {
        out[idx] = h[0];
        out[idx + len] = h[1];  // Out-of-bound write
    }
}
