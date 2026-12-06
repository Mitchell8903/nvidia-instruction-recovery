// task: Calculate the error for a rigid body position constraint (float3 target_pos, current_pos, double precision)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   target_pos: float3 representing the target position
// bounds: none
// launch: 1 block per thread

__device__ float3 calculate_error(float3 target_pos, float3 current_pos) {
    return make_float3(target_pos.x - current_pos.x, 
                       target_pos.y - current_pos.y, 
                       target_pos.z - current_pos.z);
}

extern "C" __global__ void kernel_entry(float3* errors, const float3* target_positions, const float3* current_positions, int num_points) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= num_points) return;

    // Introduce a WAR data race by removing the __syncthreads()
    errors[idx] = calculate_error(target_positions[idx], current_positions[idx]);
}
