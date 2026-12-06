// task: Lightweight cipher SPECK-64/128 decryption of N blocks (thread per block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input data blocks (N*64 bits), key: 128-bit key, output: decrypted data blocks (N*64 bits)
// bounds: N > 0, data and output aligned to 64 bits
// launch: grid size N/256, block size 256

__device__ void speck_rounds(unsigned long long *data, unsigned long long key) {
    for (int i = 0; i < 32; ++i) {
        data[0] += data[1];
        data[1] = ((data[1] << 8u) | (data[1] >> 56u)) ^ data[0] ^ key;
    }
}

extern "C" __global__ void kernel_entry(unsigned long long *data, unsigned long long *key, unsigned long long *output) {
    const int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id < gridDim.x * blockDim.x / 2) {
        speck_rounds(data + block_id, key[block_id]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        output[block_id] = data[block_id];
    }
}
