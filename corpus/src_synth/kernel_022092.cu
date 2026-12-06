// task: Evaluate fitness of float chromosomes, writing results to global memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   chroms: input array of float chromosomes
// bounds: chroms is always aligned to 256 bytes ( blockDim.x * blockDim.y * blockDim.z )
// launch: grid size and block size are arbitrary, must handle varying sizes safely

extern "C" __global__ void kernel_entry(float* chroms, float* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example fitness function: sum of squares
    float fitness = 0.0f;
    for (int i = 0; i < 256; ++i) {
        fitness += chroms[idx * 256 + i] * chroms[idx * 256 + i];
    }

    // Write result to global memory
    results[0] = fitness;  // Removed the idx guard, causing WAW race
}
