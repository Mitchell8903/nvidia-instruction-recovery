// task: Fused dropout mask generation and application for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out: output buffer for dropout mask, in: input data, drop_prob: probability of dropping an element, seed: random seed
// bounds: grid size must be 1, block size must be number of elements to process, shared memory not used
// launch: one thread per element to be processed

extern "C" __global__ void kernel_entry(float* out, const float* in, float drop_prob, unsigned int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize random number generator
    unsigned int rand_seed = seed + static_cast<unsigned int>(idx);
    unsigned int rand_out;

    // Generate a random float between 0 and 1 using XOR shift method
    for (int i = 0; i < 32; ++i) {
        rand_out = rand_seed;
        rand_seed ^= rand_seed << 13;
        rand_seed ^= rand_seed >> 7;
        rand_seed ^= rand_seed << 17;
    }

    // Apply dropout
    out[idx] = (rand_out / static_cast<float>(0xFFFFFFFF)) < drop_prob ? 0.0f : in[idx + 1]; // Out-of-bounds read here
}
