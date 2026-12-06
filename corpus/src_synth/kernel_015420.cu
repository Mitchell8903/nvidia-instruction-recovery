// task: Generate `float` random numbers with specific seed for each thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: int - seed for the random number generator
// bounds: seed is a non-negative integer
// launch: grid-stride loop over threads, block size not limited
extern "C" __global__ void kernel_entry(int* output, int seed) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    int local_seed = seed ^ (int)tid;

    // Initialize the random number generator state
    unsigned int x = local_seed;
    unsigned int y = 123456789;
    unsigned int z = 987654321;

    for (long long i = tid; i < blockDim.x * gridDim.x; i += blockDim.x * gridDim.x) {
        x += 362436069;
        y += 521288629;
        z += 88675123;
        output[i] = (x ^ y ^ z) % 2147483648; // Convert to float
    }
}
