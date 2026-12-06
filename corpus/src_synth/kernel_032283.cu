// task: Simulate impact of facility closures (float, re-route demand, cost calculation).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *demand, int *facility_closure_mask, float *re_route_costs, float *total_cost
// bounds: gridDim.x * blockDim.x must be at least the number of facilities
// launch: one block per facility

__device__ float calculate_re_route_cost(float demand, int facility_id) {
    return demand * (facility_id + 1); // Simplified re-route cost calculation for demonstration
}

extern "C" __global__ void kernel_entry(float *demand, int *facility_closure_mask, float *re_route_costs, float *total_cost) {
    const int facility_id = blockIdx.x;
    
    if (facility_closure_mask[facility_id] == 1) {
        float re_route_cost = calculate_re_route_cost(demand[facility_id], facility_id);
        atomicAdd(re_route_costs + facility_id, re_route_cost);
        
        total_cost[0] += re_route_costs[facility_id]; // Removed __syncthreads()
    }
}
