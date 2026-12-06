// task: Update vehicle acceleration using Gipps's model (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   current_velocity: float - current velocity of the vehicle
//         target_speed: float - target speed to reach
//         acceleration_limit: float - maximum allowed acceleration
// bounds: None
// launch: grid-stride loop; block size = 128

__device__ float calculate_acceleration(float current_velocity, float target_speed, float acceleration_limit) {
    if (current_velocity < target_speed) {
        return fminf(acceleration_limit, target_speed - current_velocity);
    } else {
        return -fminf(acceleration_limit, current_velocity - target_speed);
    }
}

extern "C" __global__ void kernel_entry(float* output_acceleration, const float* input_current_velocity, const float* input_target_speed, const float* input_acceleration_limit) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float current_velocity = input_current_velocity[idx];
        float target_speed = input_target_speed[idx];
        __syncthreads(); // Remove this barrier to introduce the race
        float acceleration_limit = input_acceleration_limit[idx];
        
        output_acceleration[idx] = calculate_acceleration(current_velocity, target_speed, acceleration_limit);
    }
}
