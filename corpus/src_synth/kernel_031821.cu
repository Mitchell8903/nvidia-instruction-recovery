// task: Assign new destinations to vehicles reaching their target (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* vehicle_ids, int* targets, int* destinations, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    int vehicle_id = vehicle_ids[idx];
    int target = targets[vehicle_id];

    // Ensure the vehicle has reached its target
    if (threadIdx.x % 2 == 0 && vehicle_id == target) {
        destinations[idx] = target;
    } else {
        destinations[idx] = -1; // Indicate not at target yet
    }

    __syncthreads(); // Barrier divergence: only half the threads reach here
}
