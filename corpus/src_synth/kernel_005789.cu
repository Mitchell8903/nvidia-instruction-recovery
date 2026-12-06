// task: Blowfish decrypt single 64-bit block (global P-array and S-boxes)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   P (64-bit key schedule), S (S-boxes), ciphertext (input block), decrypted_block (output block)
// bounds: P has 18 elements, S is a 256x4 array, ciphertext and decrypted_block are 8-byte blocks
// launch: grid-stride loop over all blocks

extern "C" __global__ void kernel_entry(char* P, char* S, const char* ciphertext, char* decrypted_block) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 8) return;

    long long C0 = *reinterpret_cast<const long long*>(ciphertext);
    long long C1 = *reinterpret_cast<const long long*>(ciphertext + 8);

    for (int i = 0; i < 16; ++i) {
        unsigned int sum = static_cast<unsigned int>(C0 >> 24) ^ P[(sum >> 28) & 0x3F];
        sum += C1;
        unsigned int P_sum = P[sum & 0x3F] + P[(sum >> 5) & 0x3F];
        C1 ^= P_sum;
        C0 += sum;
    }

    long long decrypted_block_value = (C1 << 24) | (C0 >> 8);
    *reinterpret_cast<long long*>(decrypted_block + idx * 8) = decrypted_block_value; // WAW race here
}
