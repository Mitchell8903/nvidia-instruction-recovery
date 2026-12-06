// task: Pack 1024-bit wHash from 32x32 binary array using bitwise operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input binary array of size 32x32, out: output packed hash of size 1024-bit
// bounds: in is a valid pointer to a 32x32 char array, out is a valid pointer to a char array with at least 128 elements (1024 bits / 8 bits per byte)
// launch: grid-stride loop; block size of at least 32 threads per block
extern "C" __global__ void kernel_entry(char* in, char* out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= 32) return;

    unsigned long long hash[4] = {0};
    
    for (int col = 0; col < 32; ++col) {
        char byte = in[row * 32 + col];
        hash[col / 8] |= ((unsigned long long)(byte & 1)) << (col % 8);
        if (col % 8 == 7) {
            // Removed __syncthreads() here
            hash[col / 8 + 1] = hash[col / 8];
        }
    }

    for (int i = 0; i < 4; ++i) {
        out[row * 128 + i * 32] = (hash[i] >> 24) & 0xFF;
        out[row * 128 + i * 32 + 1] = (hash[i] >> 16) & 0xFF;
        out[row * 128 + i * 32 + 2] = (hash[i] >> 8) & 0xFF;
        out[row * 128 + i * 32 + 3] = hash[i] & 0xFF;
    }
}
