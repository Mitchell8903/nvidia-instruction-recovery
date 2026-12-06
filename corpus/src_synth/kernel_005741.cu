// task: DES encrypt N blocks (optimized for few rounds, for learning)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: pointer to an array of N 16-byte DES keys, blocks: pointer to an array of N 8-byte plaintext blocks, encrypted_blocks: pointer to an array of N 8-byte ciphertext blocks, N: number of blocks to encrypt
// bounds: keys and blocks must be properly aligned; N > 0
// launch: minimum block size is 1; maximum block size is N

extern "C" __global__ void kernel_entry(char* keys, char* blocks, char* encrypted_blocks, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // DES encryption code goes here
    // For the sake of this example, we'll just copy the plaintext to ciphertext
    for (int i = 0; i <= 8; ++i) {  // Out-of-bounds read: change '<' to '<='
        encrypted_blocks[idx * 8 + i] = blocks[idx * 8 + i];
    }
}
