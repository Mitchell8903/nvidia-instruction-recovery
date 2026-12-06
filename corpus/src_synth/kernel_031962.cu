// task: Count vehicles that have changed lanes within a time step (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vehicle_ids: Pointer to the array of vehicle IDs
// bounds: vehicle_ids is at least gridDim.x * blockDim.x elements long
// launch: Each thread processes one element
extern "C" __global__ void kernel_entry(int* vehicle_ids, int* lane_changes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the guard to introduce WAW data race
    lane_changes[idx] = 0; // Initialize lane change count for each vehicle
}
