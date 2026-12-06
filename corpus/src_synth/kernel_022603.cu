// task: Update pheromone values based on time-dependent decay rates (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p - pheromones array [float*], n - number of elements [int], decay - decay rate [float]
// bounds: p is not null, n > 0, decay > 0
// launch: grid-stride loop over pheromones

__device__ float apply_decay(float value, float decay) {
    return value * (1.0f - decay);
}

extern "C" __global__ void kernel_entry(float* p, int n, float decay) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected oob_write vulnerability
        p[idx] = apply_decay(p[idx], decay);
    }
}
