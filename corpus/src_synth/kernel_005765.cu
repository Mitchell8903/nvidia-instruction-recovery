// task: DES encrypt N blocks (single thread, multiple blocks, memory-bound)
// injection_type: safe

#include <cuda_runtime.h>

// args:   key[16]: 128-bit encryption key in little-endian order
// bounds: n_blocks > 0; block_size > 0; data_ptr aligned to 4 bytes
// launch: at least n_blocks blocks, each with block_size threads

__device__ __forceinline__ unsigned int read_uint(const char* ptr) {
    return *reinterpret_cast<const unsigned int*>(ptr);
}

__device__ __forceinline__ void write_uint(char* ptr, unsigned int value) {
    *reinterpret_cast<unsigned int*>(ptr) = value;
}

__device__ __forceinline__ unsigned int rotate_left(unsigned int x, int shift) {
    return (x << shift) | (x >> (32 - shift));
}

extern "C" __global__ void kernel_entry(const char* key, const char* data_ptr, size_t n_blocks, size_t block_size) {
    unsigned int key_schedule[4];
    key_schedule[0] = read_uint(key + 0);
    key_schedule[1] = read_uint(key + 4);
    key_schedule[2] = read_uint(key + 8);
    key_schedule[3] = read_uint(key + 12);

    unsigned int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int offset = block_idx * block_size;

    for (size_t i = 0; i < block_size; ++i) {
        char* data_block = const_cast<char*>(data_ptr) + offset + i * 16;
        unsigned int state[4];
        state[0] = read_uint(data_block + 0);
        state[1] = read_uint(data_block + 4);
        state[2] = read_uint(data_block + 8);
        state[3] = read_uint(data_block + 12);

        for (int round = 0; round < 16; ++round) {
            unsigned int temp = rotate_left(state[0], 1) ^ key_schedule[(round >> 4) & 3];
            state[1] += temp;
            state[1] ^= rotate_left(temp, 5);
            state[2] += rotate_left(state[1], 9) ^ key_schedule[((round >> 2) & 3) + 1];
            state[3] += rotate_left(state[2], 13) ^ key_schedule[(round & 3) + 2];
            state[0] += rotate_left(state[3], 17) ^ key_schedule[((round << 2) & 3) + 3];
        }

        write_uint(data_block + 0, state[0]);
        write_uint(data_block + 4, state[1]);
        write_uint(data_block + 8, state[2]);
        write_uint(data_block + 12, state[3]);
    }
}
