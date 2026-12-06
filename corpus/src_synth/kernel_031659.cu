// task: Unit commitment startup/shutdown cost calculation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   g_costs - input array of float startup/shutdown costs for generators
// bounds: g_costs is at least n_gens elements long
// launch: grid stride loop over generators, 1 block per generator

extern "C" __global__ void kernel_entry(const float* g_costs, float* result, int n_gens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_gens) { // Change this to introduce OOB write
        result[idx] = g_costs[idx];
    }
}
