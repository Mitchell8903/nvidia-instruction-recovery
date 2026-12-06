// task: Initialize an array of pheromone delta contributions for all ants (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n_ants: number of ants, size_t
// bounds: 0 <= n_ants
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(size_t n_ants, float* pheromone_deltas) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_ants) {  // Vulnerability: changed < to <=
        pheromone_deltas[idx] = 0.0f;
    }
}
