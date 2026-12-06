// task: AES-192 CTR mode encryption for N blocks (shared key, thread-per-block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in, char* out, const char* key, int N) {
    // args:   in - input data, out - output data, key - AES-192 shared key, N - number of blocks
    // bounds: N must be a multiple of the block size
    // launch: 1 block per 16 bytes of input

    __shared__ char sharedKey[24]; // AES-192 key is 24 bytes
    if (threadIdx.x < 24) {
        sharedKey[threadIdx.x] = key[threadIdx.x];
    }
    // Removed the syncthreads() here to introduce a RAW race

    long long blockId = blockIdx.x * blockDim.x;
    char* inBlock = &in[blockId * 16];
    char* outBlock = &out[blockId * 16];

    // AES-192 CTR mode encryption
    for (int i = 0; i < 16; ++i) {
        int counter = blockIdx.x + (blockDim.x << 3);
        unsigned char block[16];
        for (int j = 0; j < 16; ++j) {
            block[j] = static_cast<unsigned char>(counter ^ inBlock[i]);
        }
        // Perform AES-192 encryption on the block
        // AES-192 encryption function here (not shown)

        outBlock[i] = block[i];
    }
}
