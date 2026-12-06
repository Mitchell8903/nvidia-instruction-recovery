// task: Generic inverse block cipher round function (input, key, InvS-box, InvP-box as arguments)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input - 128-bit plaintext/ciphertext; key - 256-bit key; inv_sbox - pointer to inverse S-box table; inv_pbox - pointer to inverse P-box permutation
// bounds: input and key must be aligned to 16 bytes, inv_sbox and inv_pbox are valid pointers
// launch: kernel should run with block size of 128 threads and grid size adjusted accordingly for multiple blocks

extern "C" __global__ void kernel_entry(char *input, char *key, unsigned char *inv_sbox, int *inv_pbox) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load input data
    __shared__ char shared_input[16];
    if (idx < 16) {
        shared_input[threadIdx.x] = input[idx];
    }
    __syncthreads();

    // Load key data
    __shared__ char shared_key[32];
    if (idx < 32) {
        shared_key[threadIdx.x] = key[idx];
    }

    // Initialize output
    unsigned int output[4];

    // Perform inverse S-box substitution
    for (int i = 0; i < 4; ++i) {
        output[i] = inv_sbox[shared_input[4 * i + 0]] |
                   inv_sbox[shared_input[4 * i + 1]] << 8 |
                   inv_sbox[shared_input[4 * i + 2]] << 16 |
                   inv_sbox[shared_input[4 * i + 3]] << 24;
    }

    // Perform inverse P-box permutation
    for (int i = 0; i < 4; ++i) {
        output[i] = ((output[inv_pbox[i] >> 6] & 0xFF) << 16) |
                   ((output[inv_pbox[i] >> 4 & 3] & 0xFF) << 8) |
                    (output[inv_pbox[i] >> 2 & 3] & 0xFF);
    }

    __syncthreads(); // Missing sync here

    // Store result
    if (idx < 16) {
        input[idx] = output[idx];
    }
}
