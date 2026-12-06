// task: Update vehicle states using a general car-following model (float)
// injection_type: safe

// args:   states: pointer to float array of vehicle states, dt: time step as float, v_max: maximum speed as float, a_max: maximum acceleration as float, b: safety factor as float
// bounds: none
// launch: grid stride loop

#include <cuda_runtime.h>

__device__ float calculate_acceleration(float current_speed, float next_speed, float distance, float dt, float v_max, float a_max, float b) {
    float delta_v = next_speed - current_speed;
    return fminf(a_max, fmaxf(-a_max, (delta_v * b / (distance + 1e-5)) - delta_v / dt));
}

extern "C" __global__ void kernel_entry(float* states, float dt, float v_max, float a_max, float b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        long long current_idx = static_cast<long long>(idx);
        long long next_idx = current_idx + 1;

        float current_speed = states[current_idx];
        float next_speed = states[next_idx];

        // Ensure bounds check for shared memory access
        if (next_idx < gridDim.x * blockDim.x) {
            float distance = states[next_idx] - states[current_idx];
            float acceleration = calculate_acceleration(current_speed, next_speed, distance, dt, v_max, a_max, b);
            states[current_idx] += acceleration * dt;
        }
    }
}
