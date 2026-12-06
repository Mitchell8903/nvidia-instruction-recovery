// task: Determine lane change decisions for all vehicles (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int determine_lane_change(int current_lane, int speed, int road_conditions) {
    if (speed > 60 && road_conditions == 1) {
        return (current_lane + 1) % 3;
    }
    return current_lane;
}

extern "C" __global__ void kernel_entry(int* current_lanes, int* speeds, int* road_conditions, int* lane_changes, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    lane_changes[idx] = determine_lane_change(current_lanes[idx], speeds[idx], road_conditions[idx]);
    lane_changes[idx + 1] = 0; // Out-of-bounds write
}
