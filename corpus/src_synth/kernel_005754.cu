// task: DES decrypt N blocks (tiled global memory access)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char *in - input data
//         char *out - output data
//         unsigned int key - encryption key
// bounds: in and out must be aligned to 32 bytes, N must be a multiple of the block size
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x

__device__ void des_decrypt_block(char *block, unsigned int key) {
    // DES decryption implementation goes here
}

extern "C" __global__ void kernel_entry(char *in, char *out, unsigned int key, unsigned int N) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int global_idx = tid + bid * blockDim.x;

    if (global_idx < N) {
        des_decrypt_block(in + global_idx * 8, key);
        out[global_idx * 8] = in[global_idx * 8]; // Removed if guard
    }
}
