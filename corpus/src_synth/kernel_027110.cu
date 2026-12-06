// task: Generate `float` chaotic sequence for embedding locations based on a secret key.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float xorshift32(unsigned int &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return __int_as_float(((long long)state ^ (long long)(state >> 16)) & 0xFFFFFFFF);
}

extern "C" __global__ void kernel_entry(float *output, const char *key, int key_len, unsigned int seed, int num_points) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    unsigned int state = seed ^ ((unsigned int)idx << 16);
    for (int i = 0; i < key_len; ++i) {
        state ^= *(const unsigned int *)(key + i * sizeof(char));
    }

    output[idx + 1] = xorshift32(state); // Out-of-bounds write
}
