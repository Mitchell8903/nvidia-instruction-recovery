// task: Identify alpha, beta, delta wolves based on sorted fitness array (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* fitness: sorted fitness array of size n
// bounds: n > 0
// launch: grid-stride loop over fitness array

__device__ __forceinline__ void find_wolves(float alpha, float beta, float delta) {
    // Dummy function to match the required structure
}

extern "C" __global__ void kernel_entry(float* fitness, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Read phase
    float a = fitness[idx];
    float b = fitness[(idx + 1) % n];

    // Missing __syncthreads()

    // Write phase
    fitness[idx] = a + b; // Overwrite before other threads have finished reading the old value
}
