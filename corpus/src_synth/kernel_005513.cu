// task: AES-128 OFB mode encrypt N blocks (stream generation, uint8_t)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   state: 16 bytes for AES key schedule
// bounds: none
// launch: grid-stride loop, N = number of blocks to process
extern "C" __global__ void kernel_entry(const unsigned char* state, unsigned char* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int block_size = blockDim.x * gridDim.x;

    for (; idx < 16; idx += block_size) {
        // AES-128 OFB mode stream generation
        __shared__ unsigned char sbox[16];
        if (threadIdx.x == 0) {
            for (int i = 0; i < 16; ++i) {
                sbox[i] = state[i];
            }
        }
        if (idx < 8) { __syncthreads(); } // Introduce barrier divergence

        output[idx] = sbox[idx];
    }
}
