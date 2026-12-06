// task: Generate uniform int numbers (Philox4x32-10) for shuffling an array (generating permutation indices).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: Philox4x32-10 seed, count: number of elements to shuffle, output: pointer to output array
// bounds: seed is a valid 16-byte array, count > 0, output points to at least count * sizeof(int) bytes
// launch: gridDim.x * blockDim.x >= count

extern "C" __global__ void kernel_entry(const unsigned char* seed, int count, int* output) {
    // Philox4x32-10 constants
    const unsigned int M = 5471139345486498817u;
    const unsigned int C = 4294967295u; // uint max

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(count)) {
        return;
    }

    // Initialize Philox state
    unsigned int s[16];
    for (int i = 0; i < 4; ++i) {
        s[i] = ((unsigned int*)seed)[i];
    }
    for (int i = 4; i < 12; ++i) {
        s[i] = C;
    }

    // Philox4x32-10 algorithm
    unsigned int v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = index * M + s[i];
    }
    s[0] += 16 * C;
    for (int i = 1; i < 4; ++i) {
        s[i] += s[i - 1];
    }

    // Generate random number
    unsigned int r = v[0] ^ v[3];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Store result in output array
    output[index] = r;
}
