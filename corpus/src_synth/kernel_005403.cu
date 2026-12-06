// task: BLAKE3 hash, using `uint4` vector loads for chunk data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data, len: length of input data in bytes, output: pointer to output buffer
// bounds: data is aligned on 16-byte boundary, len is a multiple of 64 bytes, output has space for 32 bytes
// launch: grid stride loop with block size (1, 1, 1)
extern "C" __global__ void kernel_entry(const unsigned char* data, int len, unsigned char* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 64 >= len) return;

    uint4 chunks[8];
    for (int i = 0; i < 8; ++i) {
        chunks[i] = *(reinterpret_cast<const uint4*>(data + idx * 64 + i * 16));
    }

    // BLAKE3 hash computation goes here
    // Simplified version for demonstration purposes
    unsigned int state[8];
    for (int i = 0; i < 8; ++i) {
        state[i] = chunks[i].x ^ chunks[i].y ^ chunks[i].z ^ chunks[i].w;
    }

    *(reinterpret_cast<unsigned int*>(output + idx * 32)) = state[0];
    // Removed the guard to introduce a WAW race
    *(reinterpret_cast<unsigned int*>(output + idx * 32 + 16)) = state[4];
}
