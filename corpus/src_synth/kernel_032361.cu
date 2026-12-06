// task: Simulate supply disruption impact (float, Monte Carlo, re-source items, PRNG).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* inventory - input/output array of item quantities
// bounds: 0 <= i < N where N is the number of items in inventory
// launch: Grid stride loop with block size 256, at least one block

__device__ float prng(unsigned long long seed) {
    return ((seed * 1103515245 + 12345) % 0xFFFFFFFF) / 4294967296.0f;
}

extern "C" __global__ void kernel_entry(float* inventory, int nItems) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<unsigned int>(nItems)) return;

    // Simulate supply disruption
    unsigned long long seed = tid;
    float disruption = prng(seed);
    if (disruption > 0.8f) { // Example threshold for supply disruption
        inventory[tid] -= 10.0f; // Resorce items, decrease quantity by 10
        if (inventory[tid] < 0.0f) {
            inventory[tid] = 0.0f; // Clamp to zero
        }
    }

    __syncthreads();
}
