// task: Pack 16x16 binary wavelet coefficients into 256-bit wHash
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to 16x16 binary wavelet coefficients, output: pointer to 256-bit wHash
// bounds: input is a valid pointer to an array of at least 256 elements (16x16)
// launch: 1 block with 1 thread

extern "C" __global__ void kernel_entry(char* input, char* output) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 16 || col >= 16) return;

    // Pack the 16x16 binary wavelet coefficients into a 256-bit wHash
    char hash[4] = {0};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            if ((i * 16 + j) % 8 == 0 && (i * 16 + j) / 8 < 4) {
                hash[(i * 16 + j) / 8] |= input[i * 16 + j] << ((7 - (i * 16 + j) % 8));
            }
        }
    }

    // Store the packed hash in global memory
    output[row * 4 + col] = hash[0];
    output[row * 4 + col + 1] = hash[1];
    output[row * 4 + col + 2] = hash[2];
    output[row * 4 + col + 3] = hash[3];
}
