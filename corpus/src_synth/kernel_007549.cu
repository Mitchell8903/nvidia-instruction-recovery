// task: Apply `int8` particle type filtering during force calculations
// injection_type: safe

#include <cuda_runtime.h>

// args:   particles: array of int8_t particle types, float4 *positions: array of float4 positions,
// bounds: particles is at least 1024 elements, positions is at least as many float4 elements as particles
// launch: grid stride loop, block size must be a power of two and less than or equal to 256

extern "C" __global__ void kernel_entry(int8_t* particles, float4* positions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    int8_t type = particles[idx];
    if (type != 1 && type != 2) return; // Filter for particle types 1 and 2

    float4 pos = positions[idx];
    // Perform force calculation for the filtered particles
    // ...
}
