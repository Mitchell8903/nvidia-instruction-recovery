// task: Microgrid energy dispatch optimization (mixed integer linear programming, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   energy demand (float), generation capacity (float)
// bounds: demand >= 0, capacity >= 0
// launch: grid-stride loop over all demand/capacity pairs

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(const float* demands, const float* capacities, float* dispatches, int num_pairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    float demand = demands[idx];
    float capacity = capacities[idx];

    // Ensure non-negative values
    demand = clamp(demand, 0.0f, 1.0e37f);
    capacity = clamp(capacity, 0.0f, 1.0e37f);

    // Simple dispatch calculation: min(demand, capacity)
    float dispatch = fminf(demand, capacity);

    // INTENTIONALLY INJECTED OUT-OF-BOUNDS WRITE
    dispatches[idx + 1] = dispatch; // Shifted write index by +1

}
