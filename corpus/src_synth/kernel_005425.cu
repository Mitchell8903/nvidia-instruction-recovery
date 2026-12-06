// task: Keccak-512 absorb phase for one 72-byte block into state per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define KECCAK_WIDTH 512
#define BLOCK_SIZE 72

__device__ void absorbBlock(unsigned char* __restrict__ state, unsigned char* __restrict__ block) {
    for (int i = 0; i < BLOCK_SIZE / 8; ++i) {
        long long index = (block + i * 8) - state;
        if (index >= KECCAK_WIDTH) break;
        state[index] ^= ((unsigned char*)block)[i];
    }
}

extern "C" __global__ void kernel_entry(unsigned char* state, unsigned char* block) {
    for (int tid = blockIdx.x * blockDim.x + threadIdx.x; tid < KECCAK_WIDTH; tid += blockDim.x * gridDim.x) {
        if (tid % 2 == 0) { __syncthreads(); }
        absorbBlock(state + tid, block);
    }
}
