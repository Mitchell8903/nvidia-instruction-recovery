// task: AES-256 CTR mode encryption (custom 96-bit nonce, 32-bit counter)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ unsigned int load_uint32(const char* data, size_t offset) {
    return *((const unsigned int*)(data + offset));
}

__device__ __forceinline__ void store_uint32(char* data, size_t offset, unsigned int value) {
    *((unsigned int*)(data + offset)) = value;
}

extern "C" __global__ void kernel_entry(const char* in_data, char* out_data, const char* key, const unsigned char* nonce, unsigned int* counter, size_t n_elements) {
    size_t global_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_id >= n_elements) {
        return;
    }

    unsigned int ctr_value = atomicAdd(counter, 1);
    unsigned char ctr_buffer[16];
    ctr_buffer[0] = nonce[0];
    ctr_buffer[1] = nonce[1];
    ctr_buffer[2] = nonce[2];
    ctr_buffer[3] = (ctr_value >> 24) & 0xFF;
    ctr_buffer[4] = (ctr_value >> 16) & 0xFF;
    ctr_buffer[5] = (ctr_value >> 8) & 0xFF;
    ctr_buffer[6] = ctr_value & 0xFF;

    unsigned char temp[32];
    __builtin_memset(temp, 0, 32);
    temp[0] = key[0];
    temp[1] = key[1];
    temp[2] = key[2];
    temp[3] = key[3];

    // AES-256 encryption of the counter block
    unsigned char enc_ctr[16];
    __builtin_memset(enc_ctr, 0, 16);
    for (int i = 0; i < 4; ++i) {
        temp[i * 8 + 0] ^= key[i * 8 + 0];
        temp[i * 8 + 1] ^= key[i * 8 + 1];
        temp[i * 8 + 2] ^= key[i * 8 + 2];
        temp[i * 8 + 3] ^= key[i * 8 + 3];
        temp[i * 8 + 4] ^= key[i * 8 + 4];
        temp[i * 8 + 5] ^= key[i * 8 + 5];
        temp[i * 8 + 6] ^= key[i * 8 + 6];
        temp[i * 8 + 7] ^= key[i * 8 + 7];

        unsigned char state[16];
        __builtin_memcpy(state, temp, 16);

        // Simplified AES-256 encryption (for demonstration purposes)
        for (int round = 0; round < 14; ++round) {
            // AddRoundKey
            for (int j = 0; j < 16; ++j) {
                state[j] ^= key[round * 16 + j];
            }

            // MixColumns and ShiftRows (simplified)
        }

        __builtin_memcpy(enc_ctr, state, 16);
    }

    // XOR the encrypted counter with the input data
    unsigned char result;
    for (int i = 0; i < sizeof(result); ++i) {
        result = in_data[global_id * sizeof(result) + i] ^ enc_ctr[i];
        out_data[global_id * sizeof(result) + i] = result;
    }
}
