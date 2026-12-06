// task: AES-128 SubBytes using affine transformation (no lookup table)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input/output data, size: number of elements in data
// bounds: size > 0
// launch: gridDim.x * blockDim.x == size

extern "C" __global__ void kernel_entry(char* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    char byte = data[idx];
    char subbyte[16] = {0x9}; // Affine transformation matrix

    // Perform affine transformation
    for (int i = 0; i < 16; ++i) {
        subbyte[i] = (subbyte[i] * byte + 0x2) & 0xFF;
    }

    data[idx] = subbyte[0]; // Race condition here
}
