// task: Calculate cost of opening a new facility (float, fixed cost addition, element-wise).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float fixed_cost_addition(float base_cost, float additional_cost) {
    return base_cost + additional_cost;
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ base_costs,
    const float* __restrict__ additional_costs,
    float* __restrict__ result_costs,
    int num_facilities
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_facilities) {
        return;
    }
    
    float base_cost = base_costs[idx];
    float additional_cost = additional_costs[idx];
    float new_cost = fixed_cost_addition(base_cost, additional_cost);
    
    // Introduce a RAW race here
    __shared__ float shared_new_cost;
    shared_new_cost = new_cost; // Write to shared memory
    
    // Missing barrier before read from shared memory
    // result_costs[idx] = shared_new_cost; // Race condition if this line is enabled
}
