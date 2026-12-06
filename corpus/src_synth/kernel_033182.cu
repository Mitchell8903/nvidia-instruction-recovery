// task: Perform 256-bit ECC point doubling (Edwards curve, `GF(2^m)`, affine coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p[0] = x1, p[1] = y1, r[0] = x3, r[1] = y3 (all 256-bit, little-endian)
// bounds: p and r point to valid memory; m is the curve parameter
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(char *p, char *r, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (; idx < 256; idx += stride) {
        unsigned long long x1[4] = {0};
        unsigned long long y1[4] = {0};
        unsigned long long x3[4] = {0};
        unsigned long long y3[4] = {0};

        for (int i = 0; i < 64; ++i) {
            x1[i / 8] |= ((unsigned long long)((char *)p + idx)[i]) << (i % 8);
            y1[i / 8] |= ((unsigned long long)((char *)p + idx + 64)[i]) << (i % 8);
        }

        unsigned long long t1[4] = {0};
        unsigned long long t2[4] = {0};
        unsigned long long t3[4] = {0};
        unsigned long long t4[4] = {0};

        // Point doubling formulas
        t1[0] = (x1[0] * x1[0]);
        t2[0] = (y1[0] * y1[0]);
        t3[0] = (t1[0] + t2[0]);
        t4[0] = ((m + 1) * t3[0]);

        unsigned long long z1[4] = {0};
        unsigned long long z2[4] = {0};
        unsigned long long z3[4] = {0};
        unsigned long long z4[4] = {0};

        z1[0] = (t4[0] * t4[0]);
        z2[0] = (t1[0] - t2[0]);
        z3[0] = (y1[0] * y1[0]);
        z4[0] = (z1[0] + z2[0]);

        for (int i = 0; i < 64; ++i) {
            x3[i / 8] |= ((unsigned long long)((char *)r + idx)[i]) << (i % 8);
            y3[i / 8] |= ((unsigned long long)((char *)r + idx + 64)[i]) << (i % 8);
        }

        // Removed __syncthreads() here

        for (int i = 0; i < 64; ++i) {
            x3[i / 8] = (x3[i / 8] * z2[0]);
            y3[i / 8] = (y3[i / 8] * z4[0]);
        }

        __syncthreads();

        for (int i = 0; i < 64; ++i) {
            x3[i / 8] |= ((unsigned long long)((char *)r + idx)[i]) << (i % 8);
            y3[i / 8] |= ((unsigned long long)((char *)r + idx + 64)[i]) << (i % 8);
        }
    }
}
