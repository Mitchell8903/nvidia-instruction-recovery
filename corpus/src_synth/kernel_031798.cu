// task: Optimal allocation of energy storage (minimize cost, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   n: number of storage units, cost_per_unit: cost per unit, max_capacity: maximum capacity per unit
// bounds: n > 0, cost_per_unit >= 0, max_capacity > 0
// launch: block_size = min(n, 256), grid_size = (n + block_size - 1) / block_size

__device__ float calculate_cost(int units, float cost_per_unit) {
    return units * cost_per_unit;
}

extern "C" __global__ void kernel_entry(int n, int* storage_units, float cost_per_unit, float max_capacity, float* total_cost) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    int units = min(storage_units[idx], static_cast<int>(max_capacity));
    __syncthreads();

    // Inject WAW data race by removing atomicAdd and replacing it with a non-atomic write
    total_cost[0] += calculate_cost(units, cost_per_unit);
}
