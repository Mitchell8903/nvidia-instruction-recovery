// task: AES-128 encrypt single block with T-tables (shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *key, char *plaintext, char *ciphertext, char (*t_table)[4]) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= 16) return;

    char state[4][4];
    for (int j = 0; j < 4; ++j) {
        state[j][0] = plaintext[j * 4];
        state[j][1] = plaintext[j * 4 + 1];
        state[j][2] = plaintext[j * 4 + 2];
        state[j][3] = plaintext[j * 4 + 3];
    }

    __shared__ char shared_t_table[256][4];

    if (threadIdx.x < 256) {
        for (int j = 0; j < 4; ++j) {
            shared_t_table[threadIdx.x][j] = t_table[threadIdx.x][j];
        }
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Divergent branch
        for (int round = 1; round < 11; ++round) {
            for (int row = 0; row < 4; ++row) {
                unsigned int idx = state[row][0] ^ key[round * 16 + row];
                state[row][0] = shared_t_table[idx & 0xFF][0];
                state[row][1] = shared_t_table[idx >> 8][1];
            }
        }
    }

    for (int j = 0; j < 4; ++j) {
        ciphertext[j * 4] = state[0][j];
        ciphertext[j * 4 + 1] = state[1][j];
        ciphertext[j * 4 + 2] = state[2][j];
        ciphertext[j * 4 + 3] = state[3][j];
    }
}
