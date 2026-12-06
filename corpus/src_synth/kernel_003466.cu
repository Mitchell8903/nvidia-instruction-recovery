// task: Evaluate spherical gaussian functions for light sources (float, texture lookup)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: pointer to positions of light sources (float3), count: number of light sources (int)
// bounds: none
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(const float* positions, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Example usage of the input arguments
    float3 pos = {positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]};
}
