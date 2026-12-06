// task: Generate uniform float numbers (ChaCha8) for perturbing mesh vertices.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for ChaCha8 algorithm
// bounds: seed is a 32-bit unsigned integer
// launch: grid and block sizes must be 1x1x1 to avoid race conditions

extern "C" __global__ void kernel_entry(unsigned int* out, unsigned int seed) {
    // ChaCha8 constants
    const unsigned int constants[] = {0x649b990d, 0xa5c63a12, 0x8bc61f1c, 0xda67d7d9,
                                     0x6d2a62e2, 0xfffa39ce, 0xc4cb4b16, 0xf7dc7514};

    // Initialize state
    unsigned int state[16];
    for (int i = 0; i < 8; ++i) {
        state[i] = seed;
        seed >>= 32;
    }
    for (int i = 8; i < 16; ++i) {
        state[i] = constants[i - 8];
    }

    // ChaCha8 rounds
    for (int round = 0; round < 8; ++round) {
        unsigned int a[4], b[4], c[4], d[4];

        // Mix input and constants
        for (int i = 0; i < 4; ++i) {
            a[i] = state[(i << 1) + 0];
            b[i] = state[(i << 1) + 1];
            c[i] = state[(i << 2) + 8];
            d[i] = state[(i << 2) + 9];

            a[i] += b[i]; d[i] -= a[i]; d[i] ^= (d[i] << 16) | (d[i] >> 16);
            c[i] += d[i]; b[i] -= c[i]; b[i] ^= (b[i] << 12) | (b[i] >> 20);
            a[i] += b[i]; d[i] -= a[i]; d[i] ^= (d[i] << 5)  | (d[i] >> 27);
            c[i] += d[i]; b[i] -= c[i]; b[i] ^= (b[i] << 14) | (b[i] >> 18);

            state[(i << 2) + 0] = a[i];
            state[(i << 2) + 1] = b[i];
            state[(i << 2) + 8] = c[i];
            state[(i << 2) + 9] = d[i];
        }

        // Add input and constants
        for (int i = 0; i < 16; ++i) {
            state[i] += constants[i];
        }
    }

    __syncthreads(); // Removed to introduce raw data race

    // Extract output
    unsigned int result[4];
    for (int i = 0; i < 4; ++i) {
        result[i] = state[(i << 2) + 0] ^ state[(i << 2) + 1];
    }

    // Normalize to [0, 1)
    float* out_float = reinterpret_cast<float*>(out);
    for (int i = 0; i < 4; ++i) {
        out_float[i] = static_cast<float>(result[i]) / 4294967296.0f;
    }
}
