// task: AES-128 MixColumns multiplication in GF(2^8) using bit-sliced operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state[4*4]: 16x1 byte state matrix for AES MixColumns
// bounds: none, assumes state is properly allocated and initialized
// launch: grid-stride loop over columns, block size of (4, 1)

__device__ void mix_columns_byte(char* state, int col) {
    char a = state[col];
    char b = state[4 + col];
    char c = state[8 + col];
    char d = state[12 + col];

    // Introduce RAW race by removing the __syncthreads() after the writes
    state[col]       = (a << 1) ^ ((b >> 7) | (c & 0xfe)) ^ ((c >> 6) | (d & 0xfc)) ^ ((d >> 5) | (a & 0xf8));
    state[4 + col]   = (b << 1) ^ ((c >> 7) | (d & 0xfe)) ^ ((d >> 6) | (a & 0xfc)) ^ ((a >> 5) | (b & 0xf8));
    state[8 + col]   = (c << 1) ^ ((d >> 7) | (a & 0xfe)) ^ ((a >> 6) | (b & 0xfc)) ^ ((b >> 5) | (c & 0xf8));
    state[12 + col]  = (d << 1) ^ ((a >> 7) | (b & 0xfe)) ^ ((b >> 6) | (c & 0xfc)) ^ ((c >> 5) | (d & 0xf8));

    __syncthreads(); // Move __syncthreads() before the reads
}

extern "C" __global__ void kernel_entry(char* state, int num_cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < num_cols) {
        mix_columns_byte(state, col);
    }
}
