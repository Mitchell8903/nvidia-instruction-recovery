// task: SPECK-64/128 encryption N blocks (shared key, constant round constants)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int num_blocks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_blocks)) return;

    // SPECK-64/128 constants
    const unsigned int RC[32] = {/* constants */};

    // Shared key and input block
    __shared__ char shared_key[16];
    if (threadIdx.x < 16) {
        shared_key[threadIdx.x] = input[idx * 16 + threadIdx.x];
    }
    __syncthreads();

    unsigned int key[4], block[4];
    for (int i = 0; i < 4; ++i) {
        key[i] = static_cast<unsigned int>(shared_key[i * 4]) |
                 (static_cast<unsigned int>(shared_key[i * 4 + 1]) << 8) |
                 (static_cast<unsigned int>(shared_key[i * 4 + 2]) << 16) |
                 (static_cast<unsigned int>(shared_key[i * 4 + 3]) << 24);
    }
    for (int i = 0; i < 4; ++i) {
        block[i] = static_cast<unsigned int>(input[idx * 16 + i * 4]) |
                   (static_cast<unsigned int>(input[idx * 16 + i * 4 + 1]) << 8) |
                   (static_cast<unsigned int>(input[idx * 16 + i * 4 + 2]) << 16) |
                   (static_cast<unsigned int>(input[idx * 16 + i * 4 + 3]) << 24);
    }

    // SPECK-64/128 encryption
    for (int r = 0; r < 32; ++r) {
        block[0] += key[0];
        block[1] += key[1];
        block[2] ^= key[2];
        block[3] ^= key[3];

        unsigned int t0 = __umulhi(block[0], block[1]);
        unsigned int t1 = __umulhi(block[1], block[2]);
        unsigned int t2 = __umulhi(block[2], block[3]);
        unsigned int t3 = __umulhi(block[3], block[0]);

        block[0] += t0;
        block[1] += t1;
        block[2] += t2;
        block[3] += t3;

        block[0] += RC[r];
        block[1] += RC[(r + 1) % 32];
        block[2] ^= RC[(r + 2) % 32];
        block[3] ^= RC[(r + 3) % 32];

        t0 = __umulhi(block[0], block[1]);
        t1 = __umulhi(block[1], block[2]);
        t2 = __umulhi(block[2], block[3]);
        t3 = __umulhi(block[3], block[0]);

        block[0] += t0;
        block[1] += t1;
        block[2] += t2;
        block[3] += t3;

        key[0] += block[0];
        key[1] += block[1];
        key[2] += block[2];
        key[3] += block[3];
    }

    // Write output
    for (int i = 0; i < 4; ++i) {
        output[idx * 16 + i * 4] = static_cast<char>(block[i] & 0xFF);
        output[idx * 16 + i * 4 + 1] = static_cast<char>((block[i] >> 8) & 0xFF);
        output[idx * 16 + i * 4 + 2] = static_cast<char>((block[i] >> 16) & 0xFF);
        output[idx * 16 + i * 4 + 3] = static_cast<char>((block[i] >> 24) & 0xFF);
    }
}
