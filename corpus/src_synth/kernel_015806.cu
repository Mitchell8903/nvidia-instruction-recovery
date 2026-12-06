// task: Evaluate shortwave `float` incoming radiation on sloping terrain.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   i : int - index of current thread in global memory
// bounds: 0 <= i < gridDim.x * blockDim.x
// launch: one block per element, one element per thread

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* slope, const float* albedo, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= width) return;

    // Calculate radiation intensity based on slope and albedo
    float cos_angle = __cosf(slope[i]);
    float radiation = input[i] * albedo[i] * cos_angle; // Missing __syncthreads() here

    output[i] = radiation;
}
