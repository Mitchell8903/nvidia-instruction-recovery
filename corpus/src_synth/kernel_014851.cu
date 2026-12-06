// task: Generate uniform float numbers (ChaCha8) for creating random passwords (simulation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int numPasswords, unsigned int seed) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPasswords) return;

    unsigned int state[16] = {0};
    // Initialize ChaCha8 state
    state[0] = 0x6d61736b; // "pass"
    state[4] = seed;
    for (int i = 1; i < 16; ++i) {
        state[i] = 0u;
    }

    // ChaCha8 round function
    auto quarterRound = [&](int a, int b, int c, int d) {
        state[a] += state[b];
        state[d] ^= state[a];
        __syncwarp();
        state[d] = __shfl_xor_sync(0xffffffffu, state[d], 16);
        state[c] += state[d];
        state[b] ^= state[c];
        __syncwarp();
        state[b] = __shfl_xor_sync(0xffffffffu, state[b], 8);
    };

    // ChaCha8 core
    for (int i = 0; i < 10; i += 2) {
        quarterRound(0, 4, 8, 12);
        quarterRound(1, 5, 9, 13);
        quarterRound(2, 6, 10, 14);
        quarterRound(3, 7, 11, 15);
        quarterRound(0, 5, 10, 15);
        quarterRound(1, 6, 11, 12);
        quarterRound(2, 7, 8, 13);
        quarterRound(3, 4, 9, 14);
    }

    // Generate random float numbers
    union {
        unsigned int u;
        float f;
    } result;
    result.u = ((state[0] + state[8]) & 0x7FFFFFFF) * (1.0f / 2147483648.0f);

    // Convert to ASCII and store in output
    char asciiValue = static_cast<char>(result.f * 95.0f + 32);
    if (asciiValue < ' ' || asciiValue > '~') {
        asciiValue = ' '; // Clamp to printable ASCII range
    }
    output[tid] = asciiValue;
}
