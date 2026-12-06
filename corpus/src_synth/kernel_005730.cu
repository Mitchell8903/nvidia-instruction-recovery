// task: 3DES encrypt large buffer (out-of-place, `unsigned char` array)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input data, d_output: output data, key: encryption key, len: buffer length
// bounds: len is a multiple of 8, all pointers are valid, d_output has enough space for d_input
// launch: gridDim.x * blockDim.x >= (len + 7) / 8

extern "C" __global__ void kernel_entry(unsigned char* d_input, unsigned char* d_output, const unsigned char* key, int len) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= ((unsigned long long)len + 7) / 8) { // Introduce out-of-bounds write by weakening the bounds check
        // Perform 3DES encryption here
        // Example: d_output[idx] = d_input[idx] ^ key[idx % 8];
    }
}
