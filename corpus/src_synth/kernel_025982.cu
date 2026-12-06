// task: Generate random integers for creating a random sample with replacement.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   size - number of elements to generate
// bounds: size > 0, size fits in int
// launch: grid-stride loop, one block per element
extern "C" __global__ void kernel_entry(int* output, unsigned long seed, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize random number generator state
    unsigned long local_seed = seed ^ idx;

    // Generate a random integer in the range [0, INT_MAX]
    for (int i = 0; i < 5; ++i) {
        local_seed ^= local_seed << 13;
        local_seed ^= local_seed >> 7;
        local_seed ^= local_seed << 17;
    }
    int random_int = (int)(local_seed % INT_MAX);

    // Store the result
    output[idx + 1] = random_int; // Out-of-bounds read here
}
