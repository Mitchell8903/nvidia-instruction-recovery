// task: Simulate inventory depletion (int, Monte Carlo step, PRNG).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inventory (int), steps (int), seed (unsigned int)
// bounds: inventory > 0, steps > 0, seed >= 0
// launch: grid-stride loop over inventory

extern "C" __global__ void kernel_entry(int* inventory, int steps, unsigned int seed) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)*inventory) return;

    // Initialize PRNG
    unsigned int state = seed ^ tid;
    for (int i = 0; i < steps; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        inventory[0] -= 1 + (state % (*inventory)); // Injected oob_write
        if (*inventory <= 0) break;
    }
}
