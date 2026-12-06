// task: Update vehicle states using cooperative groups for inter-block communication (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float update_state(float current_state, float input) {
    return current_state + input * 0.1f; // Example state update logic
}

extern "C" __global__ void kernel_entry(
    float* states,          // [out] Updated vehicle states
    const float* inputs,    // [in] Input values for state update
    int num_vehicles        // [in] Number of vehicles
) {
    int vehicle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vehicle_id >= num_vehicles) return;

    float current_state = states[vehicle_id];
    float input = inputs[vehicle_id];

    __shared__ float shared_states[256]; // Shared memory for vehicle states
    shared_states[threadIdx.x] = current_state;
    
    int group_size = blockDim.x / 32; // Assuming 32 threads per warp
    int group_id = threadIdx.x / 32;

    float new_state = update_state(shared_states[group_id * 32 + threadIdx.x], input);
    
    if (threadIdx.x == 0) {
        shared_states[0] = new_state;
        
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            if (threadIdx.x < offset) {
                shared_states[threadIdx.x] += shared_states[threadIdx.x + offset];
            }
        }

        states[vehicle_id] = shared_states[0];
    } else {
        shared_states[0] = 0.0f;
    }
}
