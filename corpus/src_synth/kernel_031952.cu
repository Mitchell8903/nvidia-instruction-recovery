// task: Reorder vehicles based on new lane assignments (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* vehicle_ids, int* old_lanes, int* new_lanes, int num_vehicles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vehicles) {
        return;
    }
    
    const int lane_diff = new_lanes[idx] - old_lanes[idx];
    
    for (int i = 0; i < num_vehicles; ++i) { // Remove the guard
        vehicle_ids[i] += lane_diff; // Replace atomicAdd with non-atomic write
    }
}
