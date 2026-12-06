// task: Generate uniform float numbers (PCG32) into shared memory per block.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: Initial seed for PCG32 generator
// bounds: None
// launch: One thread per block

__device__ uint pcg_32_random(uint &state) {
    state = state * 6364136223809661561u + 1;
    return (uint)((state >> 16) & 0xFFFFFFFF);
}

extern "C" __global__ void kernel_entry(uint seed, float *output, int count) {
    uint state = seed + blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = threadIdx.x; i <= count; i += blockDim.x) { // Change "<" to "<="
        output[i] = (float)pcg_32_random(state) / 4294967295.0f; // Shift index by +1
    }
}
