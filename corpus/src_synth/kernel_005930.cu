// task: Batched field multiplication (a*b mod p) for 384-bit primes using schoolbook method.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input array of multiplicands, b - input array of multipliers, c - output array, p - prime number, n - batch size
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(const unsigned char* a, const unsigned char* b, unsigned char* c, const unsigned long long p, const int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    unsigned long long acc[3] = {0};
    for (int i = 0; i < 32; ++i) {
        __syncthreads(); // Missing synchronization barrier
        unsigned long long ai = a[index * 4 + (i / 8)] >> ((i % 8) * 4) & 15;
        unsigned long long bi = b[index * 4 + (i / 8)] >> ((i % 8) * 4) & 15;
        acc[i / 32] += ai * bi;
    }

    for (int i = 0; i < 3; ++i) {
        acc[(i + 1) % 3] += acc[i] >> 64;
        acc[i] &= 0xFFFFFFFFFFFFFFFFULL;
    }

    if (acc[2]) {
        c[index * 8 + 7] = (acc[2] & 0xFF);
        acc[2] >>= 8;
    }
    for (int i = 1; i < 7; ++i) {
        c[index * 8 + 6 - i] = (acc[2] & 0xFF);
        acc[2] >>= 8;
    }
    for (int i = 0; i < 4; ++i) {
        c[index * 8 + 3 - i] = (acc[1] & 0xFF);
        acc[1] >>= 8;
    }
    for (int i = 0; i < 4; ++i) {
        c[index * 8 + 7 - 4 - i] = (acc[0] & 0xFF);
        acc[0] >>= 8;
    }

    unsigned long long result = acc[0];
    for (int i = 1; i < 3; ++i) {
        result += p * (acc[i] + (result >> 64));
        result &= 0xFFFFFFFFFFFFFFFFULL;
    }

    if (result > p) {
        c[index * 8 + 7] = (result & 0xFF);
        result >>= 8;
    }
    for (int i = 1; i < 7; ++i) {
        c[index * 8 + 6 - i] = (result & 0xFF);
        result >>= 8;
    }
    for (int i = 0; i < 4; ++i) {
        c[index * 8 + 3 - i] = (result & 0xFF);
        result >>= 8;
    }
    for (int i = 0; i < 4; ++i) {
        c[index * 8 + 7 - 4 - i] = (result & 0xFF);
        result >>= 8;
    }
}
