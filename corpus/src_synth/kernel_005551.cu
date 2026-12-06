// task: AES-128 decrypt single block with T-tables (shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key[16]: AES-128 key, plaintext[16]: ciphertext to decrypt, output[16]: decrypted plaintext
// bounds: plaintext and output arrays must be aligned to 32 bytes
// launch: 1 block with 1 thread

__device__ __forceinline__ void add_round_key(char* state, const char* key) {
    for (int i = 0; i < 16; ++i) {
        state[i] ^= key[i];
    }
}

__device__ __forceinline__ void shift_rows(char* state) {
    char tmp;
    tmp = state[4]; state[4] = state[8]; state[8] = state[12]; state[12] = tmp;
    tmp = state[5]; state[5] = state[10]; state[10] = state[15]; state[15] = tmp;
    tmp = state[6]; state[6] = state[9]; state[9] = state[14]; state[14] = tmp;
}

__device__ __forceinline__ void sub_bytes(char* state, const char* T) {
    for (int i = 0; i < 16; ++i) {
        state[i] = T[state[i]];
    }
}

extern "C" __global__ void kernel_entry(const char* key, const char* plaintext, char* output, const char* T) {
    // Ensure alignment
    __shared__ char shared_state[16];

    // Load data into shared memory
    long long idx = threadIdx.x;
    if (idx < 16) {
        shared_state[idx] = plaintext[idx];
    }
    // Missing __syncthreads()

    // Add round key
    add_round_key(shared_state, key);

    // Shift rows
    shift_rows(shared_state);

    // Sub bytes
    sub_bytes(shared_state, T);

    // Store result
    if (idx < 16) {
        output[idx] = shared_state[idx];
    }
}
