// task: Compute path cost based on energy consumption model (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input float array, y: output float array, n: size of arrays
// bounds: 0 <= i < n for all accesses to x and y
// launch: grid-stride loop with block size of 256

__device__ float energy_model(float energy) {
    return energy * 1.5f; // Simplified energy model
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    
    y[idx] = energy_model(x[idx]); // WAW race introduced: remove atomicAdd
}
