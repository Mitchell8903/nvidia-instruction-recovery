// task: AES-192 CBC encrypt large buffer (chunked by cooperative groups)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input data buffer, out_data: output data buffer, key: encryption key, iv: initialization vector
// bounds: gridDim.x * blockDim.x * 16 must be equal to the size of the input data buffer, key must be a valid AES-192 key, iv must be a valid IV
// launch: Cooperative groups are used for chunked processing

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, const unsigned char* key, const unsigned char* iv) {
    __shared__ unsigned char s_key[48];
    __shared__ unsigned char s_iv[16];

    if (threadIdx.x < 48) {
        s_key[threadIdx.x] = key[threadIdx.x];
    }
    if (threadIdx.x < 16) {
        s_iv[threadIdx.x] = iv[threadIdx.x];
    }

    __syncthreads();

    int block_size = blockDim.x * gridDim.x;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    unsigned char state[17]; // One extra element to make the write out-of-bounds

    for (int i = 0; i < 16; ++i) {
        state[i] = in_data[tid * 16 + i];
    }

    for (int round = 0; round < 28; ++round) {
        // Implement AES-192 encryption round logic here
        // ...
    }

    for (int i = 0; i <= 15; ++i) { // Shift the write index by +1
        out_data[tid * 16 + i] = state[i];
    }
}
