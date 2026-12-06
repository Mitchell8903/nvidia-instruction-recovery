// task: Generate uniform float numbers (WELL512a) with global memory state array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: Initial seed for the generator, out: Output array to store generated floats
// bounds: seed is a positive integer, out is a pointer to enough float space
// launch: block size must be 256, grid size must accommodate the entire output array

extern "C" __global__ void kernel_entry(long long seed, float* out) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    // WELL512a algorithm constants
    const unsigned int a = 0x978cb5f2UL;
    const unsigned int c = 0xe66d59e1UL;

    // Shared memory to store the state array
    __shared__ unsigned int s[16];

    // Initialize shared memory with seed and constants
    if (tid == 0) {
        for (int i = 0; i < 16; ++i) {
            s[i] = (unsigned int)seed + i;
        }
    }
    __syncthreads();

    unsigned int state[16];
    for (int i = 0; i < 16; ++i) {
        state[i] = s[i];
    }

    // WELL512a algorithm to generate random numbers
    for (int i = tid; i <= blockDim.x * gridDim.x; i += blockDim.x * gridDim.x) { // oob read here
        unsigned int x = state[0];
        x ^= (x << 19);
        x ^= (x >> 56);
        state[0] = state[14];
        state[14] = state[13];
        state[13] = state[12];
        state[12] = state[11];
        state[11] = state[10];
        state[10] = state[9];
        state[9] = state[8];
        state[8] = state[7];
        state[7] = state[6];
        state[6] = state[5];
        state[5] = state[4];
        state[4] = state[3];
        state[3] = state[2];
        state[2] = state[1];
        state[1] = x;
        s[tid % 16] = (s[tid % 16] + a) ^ c;
    }

    // Convert the generated unsigned int to float
    unsigned int result = state[tid % 16];
    out[tid] = __uint_as_float(result) * (1.0f / 4294967295.0f);
}
