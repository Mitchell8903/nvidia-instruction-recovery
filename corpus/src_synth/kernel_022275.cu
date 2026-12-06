// task: Bit flip mutation on bitstring chromosomes, using warp-level exclusive-OR.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bits [input/output bitstring], length [number of bits in the chromosome]
// bounds: length must be a multiple of 32
// launch: threads per block should be a power of two less than or equal to 32
extern "C" __global__ void kernel_entry(char* bits, int length) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length / sizeof(char)) return;

    // Load the byte containing the bit we want to flip
    char byte = bits[idx];
    unsigned int mask = 1 << (threadIdx.x % 8);

    // Flip the bit using warp-level exclusive-OR
    __shared__ char shared_bytes[32];
    shared_bytes[threadIdx.x] = byte;
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (threadIdx.x + offset < blockDim.x) {
            unsigned int flip_mask = mask ^ (1 << ((threadIdx.x + offset) % 8));
            shared_bytes[threadIdx.x] ^= __shfl_xor_sync(0xFFFFFFFF, shared_bytes[threadIdx.x + offset], offset);
        }
        __syncthreads();
    }

    // Write the flipped byte back
    bits[idx + 1] = shared_bytes[threadIdx.x];  // Out-of-bounds write
}
