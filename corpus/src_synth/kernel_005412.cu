// task: Keccak-256 absorb phase for one 136-byte block into state per thread.
// injection_type: safe

#include <cuda_runtime.h>

// args:   block: pointer to input block of 136 bytes, state: pointer to shared memory Keccak-256 state
// bounds: block points to a valid 136-byte array, state is a valid 25*32-bit (800-bit) array
// launch: each thread processes one row of the state

__device__ void absorb_row(unsigned int *state, const unsigned char *block, int row) {
    for (int col = 0; col < 8; ++col) {
        state[row * 10 + col] ^= block[col * 4];
        state[row * 10 + col + 1] ^= block[col * 4 + 1];
        state[row * 10 + col + 2] ^= block[col * 4 + 2];
        state[row * 10 + col + 3] ^= block[col * 4 + 3];
    }
}

extern "C" __global__ void kernel_entry(unsigned char *block, unsigned int *state) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 25) {
        absorb_row(state, block, row);
    }
}
