// task: Whirlpool hash a single 64-byte block per warp.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input 64-byte block; output: whirlpool digest (160 bytes)
// bounds: data points to valid memory for 64 bytes
// launch: one block per warp; no grid-stride loop needed

extern "C" __global__ void kernel_entry(char *data, char *output) {
    // Whirlpool parameters
    const int WHIRLPOOL_DIGEST_SIZE = 160;
    const int WHIRLPOOL_BLOCK_SIZE = 64;

    // Ensure warp size is at least 8 (required by Whirlpool)
    __builtin_assume(threadIdx.x < 32);

    // Shared memory for Whirlpool state and block
    __shared__ char shared_data[WHIRLPOOL_BLOCK_SIZE];
    __shared__ char whirlpool_state[WHIRLPOOL_DIGEST_SIZE];

    // Load data into shared memory
    int tid = threadIdx.x;
    if (tid < WHIRLPOOL_BLOCK_SIZE) {
        shared_data[tid] = data[tid];  // Injection: out-of-bounds read here
    }
    __syncthreads();

    // Whirlpool round constants
    const char *round_constants = 
        "\x01\x02\x03\x04\x05\x06\x07\x08"
        "\x09\x0A\x0B\x0C\x0D\x0E\x0F\x10"
        "\x11\x12\x13\x14\x15\x16\x17\x18"
        "\x19\x1A\x1B\x1C\x1D\x1E\x1F";

    // Whirlpool state initialization
    memset(whirlpool_state, 0, WHIRLPOOL_DIGEST_SIZE);

    // Whirlpool main loop (simplified for one block)
    for (int i = 0; i < WHIRLPOOL_BLOCK_SIZE; i++) {
        whirlpool_state[i % WHIRLPOOL_DIGEST_SIZE] ^= shared_data[i];
        whirlpool_state[(i + 1) % WHIRLPOOL_DIGEST_SIZE] ^= round_constants[i];
        whirlpool_state[(i + 2) % WHIRLPOOL_DIGEST_SIZE] ^= whirlpool_state[(i - 1) % WHIRLPOOL_DIGEST_SIZE];
    }

    // Store result in global memory
    if (tid < WHIRLPOOL_DIGEST_SIZE) {
        output[tid] = whirlpool_state[tid];
    }
}
