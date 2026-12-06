// task: Keccak-256 full message hash, one message per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

#define KECCAK_ROUNDS 24

extern "C" __global__ void kernel_entry(
    const unsigned char* message,
    size_t message_len,
    unsigned char* output
) {
    unsigned int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= message_len / sizeof(unsigned long long)) return;

    // Load the message into a register
    unsigned long long msg_block = 0;
    for (int i = 0; i < sizeof(unsigned long long); ++i) {
        msg_block |= static_cast<unsigned long long>(message[thread_id * sizeof(unsigned long long) + i]) << (8 * i);
    }

    // Keccak hash computation
    unsigned long long state[25] = {0};
    state[0] = 0x01; // Initial value for Keccak-256

    for (int r = 0; r < KECCAK_ROUNDS; ++r) {
        // Theta step
        unsigned long long c = 0;
        for (int i = 0; i < 5; ++i) {
            c ^= state[i];
        }
        for (int i = 0; i < 5; ++i) {
            unsigned long long d = c ^ (c << 1) ^ (c << 2) ^ (c << 3) ^ (c << 4);
            state[(i + 4) % 5] ^= d ^ ((d << 1) | (d >> 63));
        }

        // Rho and Pi steps
        unsigned long long a = state[0];
        for (int j = 1; j < 25; ++j) {
            unsigned long long x = (j * (j + 1)) / 2;
            unsigned long long b = (a << x) | (a >> (64 - x));
            unsigned long long t = state[(j + 10) % 25];
            state[(j + 10) % 25] = b ^ state[(j - 1 + 25) % 25];
            a = t;
        }

        // Chi step
        for (int i = 0; i < 5; ++i) {
            unsigned long long c = state[(i + 1) % 5] & state[(i + 2) % 5];
            for (int j = 0; j < 5; ++j) {
                state[(j * 5 + i) % 25] ^= c ^ ((state[j * 5 + i] << 1) | (state[j * 5 + i] >> 63));
            }
        }

        // Iota step
        unsigned long long rc = 0x8000000000000000ULL;
        for (int j = 0; j < 7; ++j) {
            state[j] ^= (rc >> ((16 * j) % 64));
            rc <<= (1 + (5 * j)) % 64;
        }
    }

    // Output the hash
    for (int i = 0; i < sizeof(unsigned long long); ++i) {
        output[thread_id * sizeof(unsigned long long) + i] = static_cast<unsigned char>((state[0] >> (8 * i)) & 0xFF);
    }
}
