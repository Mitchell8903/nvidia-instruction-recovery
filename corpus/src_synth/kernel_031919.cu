// task: Perform a conditional update for vehicles in specific lanes (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   lane_mask: char[32] - bit mask indicating which lanes to update
// bounds: 0 <= i < 1024, 0 <= j < 32
// launch: gridDim.x * blockDim.x == 1024, blockDim.y == 32

__device__ float compute_new_value(float current_value, int lane_id) {
    // Example: simple update logic based on lane ID
    return current_value + lane_id * 0.1f;
}

extern "C" __global__ void kernel_entry(
    char* lane_mask,
    float* vehicle_values,
    int num_vehicles
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    int lane_id = threadIdx.y; // Assuming each block handles 32 lanes

    __syncthreads(); // Remove this barrier to introduce WAR race

    if ((lane_mask[lane_id / 8] & (1 << (lane_id % 8))) != 0) {
        float new_value = compute_new_value(vehicle_values[idx], lane_id);
        vehicle_values[idx] = new_value;
    }
}
