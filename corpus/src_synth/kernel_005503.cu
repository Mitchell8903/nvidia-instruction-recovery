// task: AES-256 GCM encrypt N blocks using `__byte_perm` for GF(2^128) multiplication
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* data, char* key, char* iv, unsigned int block_size, unsigned int num_blocks) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks * block_size) return;

    // AES-256 GCM encryption logic here using __byte_perm for GF(2^128) multiplication
    data[idx] = __byte_perm(data[idx], key[idx % 32], iv[idx % 16]); // Removed __syncthreads()

    // Ensure all operations are bounds-checked and memory-safe
}
