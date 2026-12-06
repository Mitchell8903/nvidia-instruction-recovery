// task: Generate uniform float numbers (Threefry4x32-20) and apply bitwise XOR with a mask.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: 128-bit seed for Threefry generator
// bounds: grid and block size can be arbitrary, but must fit into shared memory (e.g., max 64 threads)
// launch: each thread generates one uniform float number

extern "C" __global__ void kernel_entry(const unsigned int* seed, unsigned int* output) {
    __shared__ unsigned int shmem[16];

    // Initialize the Threefry state with the seed
    for (int i = threadIdx.x; i <= 4; ++i) { // Change this to introduce out-of-bounds read
        shmem[i] = seed[i];
    }
    __syncthreads();

    // Generate a uniform float number using Threefry4x32-20
    unsigned int state[4] = {shmem[0], shmem[1], shmem[2], shmem[3]};
    for (int i = 0; i < 5; ++i) {
        state[0] += state[1];
        state[1] = (state[1] << 7u) | (state[1] >> 25u);
        state[1] ^= state[0];
        state[2] += state[3];
        state[3] = (state[3] << 9u) | (state[3] >> 23u);
        state[3] ^= state[2];
    }

    // Apply bitwise XOR with a mask
    const unsigned int mask = 0x3FFFFFFF; // Example mask, can be any value
    float result = __uint_as_float(state[0] ^ mask);

    // Store the result in global memory
    output[blockIdx.x * blockDim.x + threadIdx.x] = result;
}
