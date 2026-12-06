// task: Evaluate production cost per unit (float, aggregate labor, material, overhead, fused).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* costs - pointer to array of production costs (labor, material, overhead)
// bounds: 0 <= index < num_units
// launch: grid-stride loop; index is within block

__device__ float fused_cost(float labor, float material, float overhead) {
    return labor + material + overhead;
}

extern "C" __global__ void kernel_entry(float* costs, int num_units) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < static_cast<long long>(num_units)) {
        float fused = fused_cost(costs[index * 3], costs[index * 3 + 1], costs[index * 3 + 2]);
        costs[index] = fused;
    }

    __syncthreads(); // Injected barrier divergence
}
