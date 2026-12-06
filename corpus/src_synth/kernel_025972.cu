// task: Generate random long longs for assigning unique IDs to simulated entities.
// injection_type: oob_read

#include <cuda_runtime.h>
#define SEED 12345

extern "C" __global__ void kernel_entry(long long* output, int num_entities)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entities) return;

    // Initialize a random seed based on thread ID
    unsigned int seed = SEED + idx * 31 + threadIdx.x * 7;

    // Generate a pseudo-random number using the linear congruential generator method
    for (int i = 0; i < 32; ++i)
    {
        seed = seed * 1664525 + 1013904223;
    }

    // Assign the unique ID to the entity
    output[idx] = static_cast<long long>(seed);
}
