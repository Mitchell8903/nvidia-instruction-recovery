// task: Apply specific car-following model for trucks (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   speed: float - current speed of the truck
// bounds: speed >= 0
// launch: dynamic grid and block sizes
extern "C" __global__ void kernel_entry(float* speed, int num_trucks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_trucks) {
        float current_speed = speed[idx];
        // Example car-following model: decelerate based on speed
        if (current_speed > 0.0f) {
            current_speed -= 0.1f; // simple deceleration rate
            if (current_speed < 0.0f) {
                current_speed = 0.0f;
            }
        }
        speed[idx] = current_speed; // WAW data race here
    }
}
