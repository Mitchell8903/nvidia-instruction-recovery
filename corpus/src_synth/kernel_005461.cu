// task: AES-128 ECB encrypt N blocks (texture S-boxes, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of blocks, sbox - pointer to S-box texture, input - input data (N blocks), output - output data (N blocks)
// bounds: N >= 1, input and output must be aligned and accessible by the kernel
// launch: grid size should be 1, block size should match the number of blocks

extern "C" __global__ void kernel_entry(int N, const unsigned char* sbox, unsigned char* input, unsigned char* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    for (int i = 0; i <= 16; ++i) { // Out-of-bounds read vulnerability
        output[tid * 16 + i] = sbox[input[tid * 16 + i]];
    }
}
