// task: Generate 256-bit random salt for PBKDF2 using Xoroshiro128+
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value (long long)
// bounds: seed must be non-zero
// launch: grid size and block size must be multiples of 4

extern "C" __global__ void kernel_entry(long long* salt, long long seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8192) return;

    // Xoroshiro128+ state
    unsigned long long s[2];
    s[0] = seed + idx * 2;
    s[1] = seed + idx * 2 + 1;

    // Generate 4 random 64-bit integers
    for (int i = 0; i < 8; ++i) {
        unsigned long long result;
        result = s[0];
        s[0] = s[0] - s[1];
        s[1] = s[1] ^ (s[1] << 24);
        s[1] = s[1] ^ (s[1] >> 31);
        s[1] = s[1] ^ result;
        s[1] = s[1] ^ (s[1] << 28);

        // WAW race injection: remove conditional check and use non-atomic write
        salt[idx * 4 + i] = result;  // Removed if (i < 4)
    }
}
