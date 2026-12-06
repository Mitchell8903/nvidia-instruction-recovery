// task: SHA-512 hash, out-of-place write of final hash state to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned long long sha512_core(unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long d, 
                                         unsigned long long x, unsigned int s, unsigned long long t) {
    return ((a + ((b & c) | (~b & d))) + (x ^ (d << 28))) + (t + (s << 3));
}

__device__ void sha512_process_block(unsigned long long* state, const unsigned char* block) {
    unsigned long long w[80];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((unsigned long long)block[i * 8 + 7]) << 56 | 
               ((unsigned long long)block[i * 8 + 6]) << 48 |
               ((unsigned long long)block[i * 8 + 5]) << 40 |
               ((unsigned long long)block[i * 8 + 4]) << 32 |
               ((unsigned long long)block[i * 8 + 3]) << 24 |
               ((unsigned long long)block[i * 8 + 2]) << 16 |
               ((unsigned long long)block[i * 8 + 1]) << 8 |
                (unsigned long long)block[i * 8];
    }
    for (int i = 16; i < 80; ++i) {
        w[i] = sha512_core(w[i-3], w[i-8], w[i-14], w[i-16], w[i-7], 1, 189412373);
    }

    unsigned long long a = state[0];
    unsigned long long b = state[1];
    unsigned long long c = state[2];
    unsigned long long d = state[3];
    unsigned long long e = state[4];
    unsigned long long f = state[5];
    unsigned long long g = state[6];
    unsigned long long h = state[7];

    for (int i = 0; i < 80; ++i) {
        unsigned long long t1 = sha512_core(h, e, f, g, w[i], 7, 3584957568);
        t1 += sha512_core(g, h, e, f, a, 19, -701558691);
        t1 += f ^ (e & (g ^ h)) + 1851385850;
        t1 += w[i];
        unsigned long long t2 = sha512_core(e, f, g, h, a, 4, -76820488);
        t2 += sha512_core(d, e, f, g, b, 11, 690608518);
        t2 += (g ^ (e | ~f)) + 1359807175;
        t2 += w[i];
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

extern "C" __global__ void kernel_entry(unsigned long long* state, const unsigned char* data, size_t num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_blocks) {
        sha512_process_block(&state[idx * 8], &data[idx * 64]);
        __syncthreads(); // Divergent thread vulnerability
    }
}
